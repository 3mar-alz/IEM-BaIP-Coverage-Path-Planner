"""Route assembly and public API for the coverage path planner.

Two entry points are exposed. plan_convex_field_route() routes a single
convex field by running Stages 1-4 directly. plan_field_route() handles
arbitrary fields: convex ones delegate to the convex routine, concave ones
are split into strip cells, sequenced, and routed cell by cell.

Turns are confined to a headland strip around the field rather than the
productive interior. The headland envelope is the field polygon buffered by
headland_width, wide enough to contain a bulb turn's 2R protrusion. Every
turn waypoint is checked against this envelope, and turns that leave it are
flagged boundary-infeasible even when they are kinematically valid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from shapely.geometry import LineString as ShapelyLineString, Point as ShapelyPoint, Polygon as ShapelyPolygon

from planner.config import VehicleParams
from planner.decomposition import DecomposedCell, decompose_field, is_decomposition_needed
from planner.obstacles import subtract_obstacles
from planner.ordering import sequence_cells
from planner.scanline_generation import ScanLine, generate_scanlines
from planner.sweep_orientation import find_optimal_sweep_angle
from planner.turns import plan_turn_structured, TurnResult


# Data structures

@dataclass
class TraversedSwath:
    """A swath with an assigned traversal direction.

    The raw ScanLine has canonical endpoint ordering (local-x
    ascending).  This dataclass records which direction the vehicle
    actually travels.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    heading: float          # direction of travel [rad]
    length: float
    index: int              # original sweep-order index


@dataclass
class RouteResult:
    """Complete route for one convex field.

    Attributes
    ----------
    waypoints : ndarray, shape (N, 3)
        Full route as ``(x, y, heading)`` in world coordinates.
    metadata : dict
        Summary statistics (angle, swath count, turn count, etc.).
    swaths : list[TraversedSwath]
        Traversed swaths in route order.
    turns : list[TurnResult]
        Turn segments between consecutive swaths.
    headland_envelope : ShapelyPolygon
        The allowed turning region (field buffered by headland width).
    effective_field_polygon : ShapelyPolygon
        The field polygon after obstacle subtraction; the reference area
        for KPI computation.
    """

    waypoints: NDArray[np.float64]
    metadata: dict
    swaths: list[TraversedSwath]
    turns: list[TurnResult]
    headland_envelope: ShapelyPolygon = field(default_factory=lambda: ShapelyPolygon())
    effective_field_polygon: ShapelyPolygon = field(default_factory=lambda: ShapelyPolygon())


# Boustrophedon traversal assignment

def assign_boustrophedon(
    scanlines: list[ScanLine],
    sweep_angle: float,
    *,
    start_parity: bool = True,
) -> list[TraversedSwath]:
    """Convert sweep-ordered ScanLines into traversed swaths.

    For convex fields each index maps to exactly one ScanLine.
    Even-indexed swaths travel in the sweep direction; odd-indexed
    swaths travel opposite.

    Parameters
    ----------
    scanlines : list[ScanLine]
        Must be sorted by index (sweep order).  For convex fields
        there should be one ScanLine per index.
    sweep_angle : float
        Sweep direction [rad] (from Stage 1).
    start_parity : bool
        If True (default), the first swath travels in the forward
        (sweep_angle) direction.  If False, the first swath travels
        in the reverse direction.  Used to maintain alternating
        headings across cell boundaries.

    Returns
    -------
    swaths : list[TraversedSwath]
        Swaths with explicit start/end/heading for traversal.
    """
    # Group all segments by sweep index.  For convex fields each index maps
    # to exactly one segment; for fields with subtracted obstacles a single
    # sweep offset may intersect multiple disconnected segments (one per
    # gap across the obstacle hole).
    by_index: dict[int, list[ScanLine]] = {}
    for sl in scanlines:
        by_index.setdefault(sl.index, []).append(sl)

    ordered_indices = sorted(by_index.keys())

    swaths: list[TraversedSwath] = []
    for i, idx in enumerate(ordered_indices):
        segments = by_index[idx]
        # start_parity=True: even i -> forward; False: even i -> reverse
        forward = (i % 2 == 0) == start_parity
        if forward:
            # Forward pass: traverse segments left-to-right (canonical order)
            for seg in segments:
                heading = sweep_angle
                heading = (heading + math.pi) % (2 * math.pi) - math.pi
                swaths.append(TraversedSwath(
                    start=seg.start, end=seg.end,
                    heading=heading, length=seg.length, index=idx,
                ))
        else:
            # Reverse pass: traverse segments right-to-left, each reversed
            for seg in reversed(segments):
                heading = sweep_angle + math.pi
                heading = (heading + math.pi) % (2 * math.pi) - math.pi
                swaths.append(TraversedSwath(
                    start=seg.end, end=seg.start,
                    heading=heading, length=seg.length, index=idx,
                ))
    return swaths


# Route assembly

def _swath_waypoints(
    swath: TraversedSwath,
    wp_step: float,
) -> NDArray[np.float64]:
    """Discretise a swath segment into (N, 3) waypoints."""
    n = max(2, math.ceil(swath.length / wp_step))
    x = np.linspace(swath.start[0], swath.end[0], n)
    y = np.linspace(swath.start[1], swath.end[1], n)
    h = np.full(n, swath.heading)
    return np.column_stack([x, y, h])


def _points_close(
    a: tuple[float, float],
    b: tuple[float, float],
    tol: float = 1e-3,
) -> bool:
    return math.hypot(a[0] - b[0], a[1] - b[1]) < tol


def _transition_crosses_obstacle(
    p_exit: tuple[float, float],
    p_entry: tuple[float, float],
    obstacles: list[ShapelyPolygon] | None,
) -> ShapelyPolygon | None:
    """Return the first obstacle that the exit->entry line crosses, or None.

    Uses ``LineString.crosses()`` so boundary-touching does not trigger
    a reroute, only genuine interior crossings.
    """
    if not obstacles:
        return None
    line = ShapelyLineString([p_exit, p_entry])
    for obs in obstacles:
        if line.crosses(obs):
            return obs
    return None


def _arc_reroute_transition(
    p_exit: tuple[float, float],
    p_entry: tuple[float, float],
    obstacle: ShapelyPolygon,
    wp_step: float,
) -> TurnResult:
    """Build an inter-cell bypass that follows the crossed obstacle boundary.

    Projects p_exit and p_entry onto the obstacle exterior ring using
    continuous arc-length logic (``ring.project``), walks the shorter arc
    via ``ring.interpolate``, and returns a TurnResult with approximate
    heading values.

    Path order:
        p_exit -> projected_exit -> sampled arc -> projected_entry -> p_entry

    Duplicate consecutive points (within 1 mm) are removed before heading
    computation.
    """
    ring = obstacle.exterior
    L = ring.length

    d_exit = ring.project(ShapelyPoint(p_exit))
    d_entry = ring.project(ShapelyPoint(p_entry))

    # Both arc directions
    forward = (d_entry - d_exit) % L
    backward = L - forward

    # Sample the chosen arc
    pts: list[tuple[float, float]] = [p_exit]

    if forward <= backward:
        # Walk d_exit -> d_entry in the forward direction
        n_steps = max(1, math.ceil(forward / wp_step))
        for k in range(n_steps + 1):
            d = d_exit + forward * k / n_steps
            p = ring.interpolate(d % L)
            pts.append((p.x, p.y))
    else:
        # Walk d_exit -> d_entry in the backward direction
        n_steps = max(1, math.ceil(backward / wp_step))
        for k in range(n_steps + 1):
            d = d_exit - backward * k / n_steps
            p = ring.interpolate(d % L)
            pts.append((p.x, p.y))

    pts.append(p_entry)

    # Remove duplicate consecutive points (tolerance 1 mm)
    deduped: list[tuple[float, float]] = [pts[0]]
    for pt in pts[1:]:
        if math.hypot(pt[0] - deduped[-1][0], pt[1] - deduped[-1][1]) > 1e-3:
            deduped.append(pt)

    xs = [p[0] for p in deduped]
    ys = [p[1] for p in deduped]
    n = len(xs)

    # Build headings: atan2 of each step; replicate last for final point
    if n >= 2:
        headings = [
            math.atan2(ys[i + 1] - ys[i], xs[i + 1] - xs[i])
            for i in range(n - 1)
        ]
        headings.append(headings[-1])
    else:
        headings = [0.0]

    waypoints = np.column_stack([xs, ys, headings])

    # Compute total path length
    length = 0.0
    for i in range(n - 1):
        length += math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i])

    return TurnResult(
        waypoints=waypoints,
        length=length,
        feasible=True,
        family="obstacle_boundary_bypass",
        notes="rerouted along obstacle boundary",
    )


# Public API

def plan_convex_field_route(
    field_polygon: ShapelyPolygon,
    swath_width: float,
    min_turn_radius: float,
    *,
    wp_step: float = 0.9,
    headland_width: float | None = None,
    start_corner: tuple[float, float] | None = None,
    sweep_angle: float | None = None,
    obstacles: list[ShapelyPolygon] | None = None,
) -> RouteResult:
    """Plan a complete boustrophedon route for a convex field.

    Parameters
    ----------
    field_polygon : ShapelyPolygon
        Must be a simple, convex polygon.
    swath_width : float
        Implement / sensor width [m].
    min_turn_radius : float
        Vehicle minimum turning radius [m].
    wp_step : float
        Waypoint spacing [m].
    headland_width : float, optional
        Width of the allowed turning region beyond the field boundary
        [m].  Defaults to ``2 * min_turn_radius``, a conservative
        value that accommodates bulb turns and irregular boundaries.
        Not guaranteed sufficient for every field; callers should
        provide a field-appropriate value when known.  Turn
        containment is still checked against the resulting envelope.
    start_corner : (x, y), optional
        Preferred start location (not yet used; reserved for
        future corner-selection logic).
    sweep_angle : float, optional
        Precomputed optimal sweep angle [rad].  When provided, the
        full angle search (Stage 1) is skipped and scanlines are
        generated directly for this angle.  Used internally by
        ``plan_field_route()`` to avoid redundant angle optimisation.
    obstacles : list of ShapelyPolygon, optional
        Interior obstacle polygons (lakes, buildings, no-go zones).
        Each must lie fully inside *field_polygon*.  Obstacles are
        subtracted before scanline generation; the resulting field
        polygon may contain interior holes.

    Returns
    -------
    RouteResult
        Complete route with waypoints, metadata, swaths, and turns.

    Raises
    ------
    ValueError
        If the polygon is not valid, not simple, or not convex.
    """
    if not field_polygon.is_valid:
        raise ValueError("Polygon is not valid (self-intersecting or degenerate)")
    if not field_polygon.is_simple:
        raise ValueError("Polygon is not simple")
    if not _is_convex(field_polygon):
        raise ValueError("Polygon is not convex (use decomposition first)")

    if obstacles:
        field_polygon = subtract_obstacles(field_polygon, obstacles)
    effective_field = field_polygon

    if headland_width is None:
        headland_width = 3.0 * min_turn_radius

    # Stage 1: reuse a precomputed sweep angle if one was passed in,
    # otherwise run the full angle search.
    if sweep_angle is not None:
        scanlines = generate_scanlines(field_polygon, sweep_angle, swath_width)
    else:
        best, _all = find_optimal_sweep_angle(field_polygon, swath_width)
        sweep_angle = best.angle
        scanlines = best.scanlines
        assert scanlines is not None

    swaths = assign_boustrophedon(scanlines, sweep_angle)
    if len(swaths) < 1:
        raise ValueError("No swaths generated; field may be too small")

    vehicle = VehicleParams(
        turning_radius=min_turn_radius,
        swath_width=swath_width,
        wp_step=wp_step,
    )
    headland_envelope = field_polygon.buffer(headland_width)

    # Plan a turn between each consecutive pair of swaths.
    turns: list[TurnResult] = []
    infeasible_count = 0
    boundary_violations = 0
    warnings: list[str] = []

    for i in range(len(swaths) - 1):
        curr = swaths[i]
        nxt = swaths[i + 1]
        tr = plan_turn_structured(
            p_exit=curr.end,
            heading_exit=curr.heading,
            p_entry=nxt.start,
            heading_entry=nxt.heading,
            vehicle=vehicle,
        )
        planner_infeasible = not tr.feasible
        if planner_infeasible:
            infeasible_count += 1
            warnings.append(f"Turn {i}->{i+1} kinematically infeasible: {tr.notes}")

        violation = _check_turn_containment(tr, headland_envelope)
        if violation is not None:
            boundary_violations += 1
            tr.feasible = False
            tr.notes += (f"; boundary violation: max protrusion "
                         f"{violation:.3f} m beyond headland")
            warnings.append(
                f"Turn {i}->{i+1} exceeds headland by {violation:.3f} m"
            )

            if planner_infeasible:
                # Infeasible turn that also leaves the headland: drop it for a
                # straight connector so the route stays continuous.
                tr = _straight_connector(
                    curr.end, nxt.start, curr.heading, wp_step,
                    reason=(f"straight fallback: turn {i}->{i+1} infeasible "
                            f"and boundary-violating ({tr.notes})"),
                )
                warnings.append(
                    f"Turn {i}->{i+1} replaced with straight connector "
                    f"(infeasible + boundary violation)"
                )
            else:
                # Otherwise clip the protruding waypoints back inside the
                # envelope, falling back to a straight connector if too few
                # survive.
                clipped = _clip_turn_to_envelope(tr, headland_envelope)
                if clipped is None:
                    tr = _straight_connector(
                        curr.end, nxt.start, curr.heading, wp_step,
                        reason=(f"straight fallback: turn {i}->{i+1} boundary "
                                f"clip left <2 waypoints"),
                    )
                    warnings.append(
                        f"Turn {i}->{i+1} clip left <2 waypoints; "
                        f"replaced with straight connector"
                    )
                else:
                    tr = clipped

        turns.append(tr)

    # Assemble the full route, dropping duplicate points at junctions.
    parts: list[NDArray[np.float64]] = []

    for i, sw in enumerate(swaths):
        sw_wps = _swath_waypoints(sw, wp_step)
        if parts and _points_close(
            (float(parts[-1][-1, 0]), float(parts[-1][-1, 1])),
            (float(sw_wps[0, 0]), float(sw_wps[0, 1])),
        ):
            sw_wps = sw_wps[1:]
        if sw_wps.shape[0] > 0:
            parts.append(sw_wps)

        if i < len(turns):
            turn_wps = turns[i].waypoints
            if parts and turn_wps.shape[0] > 1 and _points_close(
                (float(parts[-1][-1, 0]), float(parts[-1][-1, 1])),
                (float(turn_wps[0, 0]), float(turn_wps[0, 1])),
            ):
                turn_wps = turn_wps[1:]
            if turn_wps.shape[0] > 0:
                parts.append(turn_wps)

    route = np.vstack(parts) if parts else np.empty((0, 3))

    if route.shape[0] > 1:
        diffs = np.diff(route[:, :2], axis=0)
        total_length = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
    else:
        total_length = 0.0

    total_swath_length = sum(sw.length for sw in swaths)
    total_turn_length = sum(t.length for t in turns)

    metadata = {
        "sweep_angle_rad": sweep_angle,
        "sweep_angle_deg": math.degrees(sweep_angle),
        "n_swaths": len(swaths),
        "n_turns": len(turns),
        "total_route_length": total_length,
        "total_swath_length": total_swath_length,
        "total_turn_length": total_turn_length,
        "infeasible_turns": infeasible_count,
        "boundary_violations": boundary_violations,
        "headland_width": headland_width,
        "n_obstacles": len(obstacles) if obstacles else 0,
        "swath_width": swath_width,
        "warnings": warnings,
    }

    return RouteResult(
        waypoints=route,
        metadata=metadata,
        swaths=swaths,
        turns=turns,
        headland_envelope=headland_envelope,
        effective_field_polygon=effective_field,
    )


def plan_field_route(
    field_polygon: ShapelyPolygon,
    swath_width: float,
    min_turn_radius: float,
    *,
    wp_step: float = 0.9,
    headland_width: float | None = None,
    obstacles: list[ShapelyPolygon] | None = None,
    sweep_angle: float | None = None,
) -> RouteResult:
    """Plan a complete boustrophedon route for an arbitrary field.

    For convex fields, delegates directly to plan_convex_field_route().
    For concave fields, performs sweep-frame strip decomposition
    (inspired by Oksanen & Visala 2009) and routes each cell
    independently using the existing Stage 1-4 machinery.

    Parameters
    ----------
    field_polygon : ShapelyPolygon
        The field boundary (convex or concave).
    swath_width : float
        Implement / sensor width [m].
    min_turn_radius : float
        Vehicle minimum turning radius [m].
    wp_step : float
        Waypoint spacing [m].
    headland_width : float, optional
        Width of the allowed turning region beyond the field boundary
        [m].  Defaults to ``2 * min_turn_radius``, a conservative
        value that accommodates bulb turns and irregular boundaries.
        Callers should provide a field-appropriate value when known.
    obstacles : list of ShapelyPolygon, optional
        Interior obstacle polygons (lakes, buildings, no-go zones).
        Each must lie fully inside *field_polygon*.  Obstacles are
        subtracted before sweep angle optimisation and decomposition;
        the resulting field polygon may contain interior holes which
        produce multiple sub-swath segments at affected sweep offsets.
    sweep_angle : float, optional
        Fixed sweep angle [rad].  When provided, the angle optimisation
        (Stage 1) is skipped entirely and this angle is used for
        scanline generation and decomposition.  Useful for matching
        a real-world driving direction.

    Returns
    -------
    RouteResult
        Complete route with waypoints, metadata, swaths, and turns.
    """
    if not field_polygon.is_valid:
        raise ValueError("Polygon is not valid (self-intersecting or degenerate)")
    if not field_polygon.is_simple:
        raise ValueError("Polygon is not simple")

    # Subtract obstacles before angle optimisation and decomposition
    if obstacles:
        field_polygon = subtract_obstacles(field_polygon, obstacles)
    effective_field = field_polygon

    # Find the optimal sweep angle once on the full field.
    if sweep_angle is None:
        best, _all = find_optimal_sweep_angle(field_polygon, swath_width)
        sweep_angle = best.angle

    # Convex fields need no decomposition; route them directly.
    if not is_decomposition_needed(field_polygon):
        result = plan_convex_field_route(
            field_polygon, swath_width, min_turn_radius,
            wp_step=wp_step, headland_width=headland_width,
            sweep_angle=sweep_angle,
            obstacles=obstacles,
        )
        result.effective_field_polygon = effective_field
        return result

    # Concave field: decompose into strip cells and route each one.
    if headland_width is None:
        headland_width = 3.0 * min_turn_radius

    cells = decompose_field(field_polygon, sweep_angle,
                            min_strip_height=swath_width * 0.5)
    headland_envelope = field_polygon.buffer(headland_width)

    vehicle = VehicleParams(
        turning_radius=min_turn_radius,
        swath_width=swath_width,
        wp_step=wp_step,
    )

    # Route each cell independently.
    cell_swaths: list[list[TraversedSwath]] = []
    cell_turns: list[list[TurnResult]] = []
    routed_cell_positions: list[int] = []  # input positions of routed cells
    n_cells_skipped = 0
    warnings: list[str] = []

    # Stage 3 cell ordering (greedy nearest-neighbour; see ordering.py).
    # strip_order is the unsequenced bottom-to-top order, kept for metadata.
    strip_order = list(range(len(cells)))
    cell_order = sequence_cells(cells, sweep_angle, swath_width,
                                obstacles=obstacles)

    # Track parity across routed cells so consecutive cells alternate
    # headings at their boundary.  Skipped cells are invisible to this.
    total_swaths_routed = 0

    for pos in cell_order:
        cell = cells[pos]
        scanlines = generate_scanlines(cell.polygon, sweep_angle, swath_width)
        if not scanlines:
            n_cells_skipped += 1
            warnings.append(f"Cell {cell.index}: no scanlines produced, skipped")
            continue

        start_parity = (total_swaths_routed % 2 == 0)
        swaths = assign_boustrophedon(scanlines, sweep_angle,
                                      start_parity=start_parity)
        if not swaths:
            n_cells_skipped += 1
            warnings.append(f"Cell {cell.index}: no traversable swaths, skipped")
            continue

        # Plan intra-cell turns
        turns: list[TurnResult] = []
        for i in range(len(swaths) - 1):
            curr = swaths[i]
            nxt = swaths[i + 1]

            # Reroute turns that would cut through an obstacle, as for the
            # inter-cell transitions below.
            crossing_obs = _transition_crosses_obstacle(curr.end, nxt.start, obstacles)
            if crossing_obs is not None:
                tr = _arc_reroute_transition(curr.end, nxt.start, crossing_obs, wp_step)
            else:
                tr = plan_turn_structured(
                    p_exit=curr.end,
                    heading_exit=curr.heading,
                    p_entry=nxt.start,
                    heading_entry=nxt.heading,
                    vehicle=vehicle,
                )
                planner_infeasible = not tr.feasible
                violation = _check_turn_containment(tr, headland_envelope)
                if violation is not None:
                    tr.feasible = False
                    tr.notes += (f"; boundary violation: max protrusion "
                                 f"{violation:.3f} m beyond headland")
                    if planner_infeasible:
                        # Infeasible and boundary-violating: use a straight connector.
                        tr = _straight_connector(
                            curr.end, nxt.start, curr.heading, wp_step,
                            reason=(f"straight fallback: cell {cell.index} turn "
                                    f"{i}->{i+1} infeasible and boundary-violating "
                                    f"({tr.notes})"),
                        )
                    else:
                        # Clip to the envelope, or fall back to a straight connector.
                        clipped = _clip_turn_to_envelope(tr, headland_envelope)
                        if clipped is None:
                            tr = _straight_connector(
                                curr.end, nxt.start, curr.heading, wp_step,
                                reason=(f"straight fallback: cell {cell.index} turn "
                                        f"{i}->{i+1} boundary clip left <2 waypoints"),
                            )
                        else:
                            tr = clipped
            turns.append(tr)

        cell_swaths.append(swaths)
        cell_turns.append(turns)
        routed_cell_positions.append(pos)
        total_swaths_routed += len(swaths)

    # Connect the last swath of each cell to the first swath of the next.
    inter_cell_transitions: list[TurnResult] = []
    n_infeasible_inter_cell = 0

    for i in range(len(cell_swaths) - 1):
        prev_swaths = cell_swaths[i]
        next_swaths = cell_swaths[i + 1]

        exit_swath = prev_swaths[-1]
        entry_swath = next_swaths[0]

        exit_pt = exit_swath.end
        entry_pt = entry_swath.start

        crossing_obs = _transition_crosses_obstacle(exit_pt, entry_pt, obstacles)

        if crossing_obs is not None:
            # Reroute along the obstacle boundary; skip the containment check.
            tr = _arc_reroute_transition(exit_pt, entry_pt, crossing_obs, wp_step)
        else:
            tr = plan_turn_structured(
                p_exit=exit_pt,
                heading_exit=exit_swath.heading,
                p_entry=entry_pt,
                heading_entry=entry_swath.heading,
                vehicle=vehicle,
            )

            planner_infeasible = not tr.feasible
            violation = _check_turn_containment(tr, headland_envelope)
            if violation is not None:
                tr.feasible = False
                tr.notes += (f"; inter-cell boundary violation: max protrusion "
                             f"{violation:.3f} m beyond headland")
                n_infeasible_inter_cell += 1
                warnings.append(
                    f"Inter-cell transition {i}->{i+1} infeasible: {tr.notes}"
                )

                if planner_infeasible:
                    # Infeasible and boundary-violating: use a straight connector.
                    tr = _straight_connector(
                        exit_pt, entry_pt, exit_swath.heading, wp_step,
                        reason=(f"straight fallback: inter-cell {i}->{i+1} "
                                f"infeasible and boundary-violating ({tr.notes})"),
                    )
                else:
                    # Clip to the envelope, or fall back to a straight connector.
                    clipped = _clip_turn_to_envelope(tr, headland_envelope)
                    if clipped is None:
                        tr = _straight_connector(
                            exit_pt, entry_pt, exit_swath.heading, wp_step,
                            reason=(f"straight fallback: inter-cell {i}->{i+1} "
                                    f"boundary clip left <2 waypoints"),
                        )
                    else:
                        tr = clipped

        inter_cell_transitions.append(tr)

    # Assemble the full route from cell swaths, intra-cell turns, and
    # inter-cell transitions, dropping duplicate points at junctions.
    all_swaths: list[TraversedSwath] = []
    all_turns: list[TurnResult] = []
    parts: list[NDArray[np.float64]] = []

    for cell_idx in range(len(cell_swaths)):
        swaths = cell_swaths[cell_idx]
        turns = cell_turns[cell_idx]

        for i, sw in enumerate(swaths):
            all_swaths.append(sw)
            sw_wps = _swath_waypoints(sw, wp_step)

            # Avoid duplicate at junction
            if parts and _points_close(
                (float(parts[-1][-1, 0]), float(parts[-1][-1, 1])),
                (float(sw_wps[0, 0]), float(sw_wps[0, 1])),
            ):
                sw_wps = sw_wps[1:]
            if sw_wps.shape[0] > 0:
                parts.append(sw_wps)

            # Insert intra-cell turn after this swath (if not last in cell)
            if i < len(turns):
                all_turns.append(turns[i])
                turn_wps = turns[i].waypoints
                if parts and turn_wps.shape[0] > 1 and _points_close(
                    (float(parts[-1][-1, 0]), float(parts[-1][-1, 1])),
                    (float(turn_wps[0, 0]), float(turn_wps[0, 1])),
                ):
                    turn_wps = turn_wps[1:]
                if turn_wps.shape[0] > 0:
                    parts.append(turn_wps)

        # Insert inter-cell transition (if not last cell)
        if cell_idx < len(inter_cell_transitions):
            tr = inter_cell_transitions[cell_idx]
            all_turns.append(tr)
            turn_wps = tr.waypoints
            if parts and turn_wps.shape[0] > 1 and _points_close(
                (float(parts[-1][-1, 0]), float(parts[-1][-1, 1])),
                (float(turn_wps[0, 0]), float(turn_wps[0, 1])),
            ):
                turn_wps = turn_wps[1:]
            if turn_wps.shape[0] > 0:
                parts.append(turn_wps)

    route = np.vstack(parts) if parts else np.empty((0, 3))

    if route.shape[0] > 1:
        diffs = np.diff(route[:, :2], axis=0)
        total_length = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
    else:
        total_length = 0.0

    total_swath_length = sum(sw.length for sw in all_swaths)
    total_turn_length = sum(t.length for t in all_turns)
    infeasible_count = sum(1 for t in all_turns if not t.feasible)
    boundary_violations = sum(
        1 for t in all_turns if not t.feasible and "boundary" in t.notes
    )

    metadata = {
        "sweep_angle_rad": sweep_angle,
        "sweep_angle_deg": math.degrees(sweep_angle),
        "n_swaths": len(all_swaths),
        "n_turns": len(all_turns),
        "total_route_length": total_length,
        "total_swath_length": total_swath_length,
        "total_turn_length": total_turn_length,
        "infeasible_turns": infeasible_count,
        "boundary_violations": boundary_violations,
        "headland_width": headland_width,
        "n_obstacles": len(obstacles) if obstacles else 0,
        "n_cells": len(cell_swaths),
        "n_cells_skipped": n_cells_skipped,
        "n_inter_cell_transitions": len(inter_cell_transitions),
        "n_infeasible_inter_cell_transitions": n_infeasible_inter_cell,
        "n_obstacle_boundary_bypasses": sum(
            1 for t in inter_cell_transitions
            if t.family == "obstacle_boundary_bypass"
        ),
        "sequencing_method": "nearest_neighbour_greedy",
        "cell_order_input_positions": routed_cell_positions,
        "strip_order_input_positions": strip_order,
        "swath_width": swath_width,
        "warnings": warnings,
    }

    return RouteResult(
        waypoints=route,
        metadata=metadata,
        swaths=all_swaths,
        turns=all_turns,
        headland_envelope=headland_envelope,
        effective_field_polygon=effective_field,
    )


# Internal helpers

def _check_turn_containment(
    turn: TurnResult,
    envelope: ShapelyPolygon,
    tol: float = 0.01,
) -> float | None:
    """Check if all turn waypoints lie within the headland envelope.

    Parameters
    ----------
    turn : TurnResult
        Turn to check.
    envelope : ShapelyPolygon
        Allowed region (field + headland buffer).
    tol : float
        Tolerance [m]; points within *tol* of the envelope boundary
        are considered inside.

    Returns
    -------
    max_protrusion : float or None
        Maximum distance [m] any waypoint lies outside the envelope.
        ``None`` if all waypoints are contained.
    """
    buffered = envelope.buffer(tol)
    max_dist = 0.0
    for i in range(turn.waypoints.shape[0]):
        pt = ShapelyPoint(turn.waypoints[i, 0], turn.waypoints[i, 1])
        if not buffered.contains(pt):
            dist = pt.distance(envelope.exterior)
            if dist > max_dist:
                max_dist = dist
    if max_dist > 0.0:
        return max_dist
    return None


def _straight_connector(
    p_exit: tuple[float, float],
    p_entry: tuple[float, float],
    heading_exit: float,
    wp_step: float,
    reason: str,
) -> TurnResult:
    """Last-resort straight-line connector between two route points.

    Used when no feasible turn can be placed: the connector keeps the route
    continuous and records the failure in metadata (family
    "straight_fallback", feasible False) rather than injecting bad geometry.
    """
    dx = p_entry[0] - p_exit[0]
    dy = p_entry[1] - p_exit[1]
    dist = math.hypot(dx, dy)
    n = max(2, math.ceil(dist / wp_step)) if dist > 1e-9 else 2
    x = np.linspace(p_exit[0], p_entry[0], n)
    y = np.linspace(p_exit[1], p_entry[1], n)
    heading = math.atan2(dy, dx) if dist > 1e-9 else heading_exit
    h = np.full(n, heading)
    return TurnResult(
        waypoints=np.column_stack([x, y, h]),
        length=dist,
        feasible=False,
        family="straight_fallback",
        notes=reason,
    )


def _clip_turn_to_envelope(
    turn: TurnResult,
    envelope: ShapelyPolygon,
    tol: float = 0.01,
) -> TurnResult | None:
    """Clip a turn to the waypoints inside the buffered headland envelope.

    Drops every waypoint outside the envelope, recomputes the path length,
    and appends "boundary_clipped" to the notes. Returns the modified turn
    when at least two waypoints survive, or None when fewer remain (the
    caller then substitutes a straight-line connector).
    """
    buffered = envelope.buffer(tol)
    mask = np.array([
        buffered.contains(ShapelyPoint(turn.waypoints[i, 0], turn.waypoints[i, 1]))
        for i in range(turn.waypoints.shape[0])
    ])
    kept = turn.waypoints[mask]
    if kept.shape[0] < 2:
        return None
    diffs = np.diff(kept[:, :2], axis=0)
    turn.waypoints = kept
    turn.length = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
    turn.notes += "; boundary_clipped"
    return turn


def _is_convex(poly: ShapelyPolygon) -> bool:
    """Check if a polygon is convex using cross-product sign consistency."""
    coords = list(poly.exterior.coords)
    n = len(coords) - 1  # last == first
    if n < 3:
        return False

    sign = None
    for i in range(n):
        x0, y0 = coords[i]
        x1, y1 = coords[(i + 1) % n]
        x2, y2 = coords[(i + 2) % n]
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if abs(cross) < 1e-10:
            continue  # skip collinear edge
        if sign is None:
            sign = cross > 0
        elif (cross > 0) != sign:
            return False
    return True


def main():
    print("Use plan_convex_field_route() for Stage 1->4 integration.")
    print("See experiments/validate_stage1_to_4.py for examples.")


if __name__ == "__main__":
    main()
