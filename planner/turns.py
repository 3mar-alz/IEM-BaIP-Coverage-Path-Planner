"""Stage 4: turn planning between consecutive sweep lines.

Generates kinematically feasible turns connecting the end of one scan line
to the start of the next, respecting the vehicle's minimum turning radius R.

Turn geometry is built in a local sweep frame where the current scan
direction is +x and the perpendicular toward the next line is +y, then
rotated back into world coordinates. Two families are used, selected by the
perpendicular line spacing d_perp:

- Pi-turn (U-turn): two quarter-circle arcs of radius R joined by an
  optional straight segment, used when d_perp >= 2R. This is the standard
  headland turn implemented in Fields2Cover (Mier et al. 2023).
- Bulb turn: a forward extension of R followed by a 180-degree arc of
  radius R, used when d_perp < 2R, where the headland is too narrow for a
  pi-turn. It protrudes laterally by 2R, which is acceptable in the
  headland since the vehicle is already outside the coverage zone.

A 1 mm tolerance is applied to the 2R threshold to avoid floating-point edge
cases. Each turn is returned as an (N, 3) array of (x, y, heading) in world
coordinates sampled at roughly wp_step spacing; the first row is the exit
point and the last is the next entry point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from planner.config import VehicleParams
from planner.geometry import make_arc, rotation_matrix, wrap_angle


# Tolerance for the pi-turn / bulb-turn switching rule [m].
_SWITCH_TOL: float = 1e-3


# Data structures

@dataclass
class TurnResult:
    """Structured output from the turn planner.

    Attributes
    ----------
    waypoints : ndarray, shape (N, 3)
        Columns ``(x, y, heading)`` in world coordinates.
    length : float
        Total arc-length of the turn path [m].
    feasible : bool
        False if the turn is kinematically infeasible (a non-boustrophedon
        geometry) or if the caller set it False after a boundary check.
    family : str
        Turn family used: "pi", "bulb", "straight", or "non_boustrophedon".
    notes : str
        Additional information, e.g. why the turn is infeasible.
    """

    waypoints: NDArray[np.float64]
    length: float
    feasible: bool
    family: str
    notes: str = ""


# Public API

def plan_turn_structured(
    p_exit: tuple[float, float],
    heading_exit: float,
    p_entry: tuple[float, float],
    heading_entry: float,
    vehicle: VehicleParams,
) -> TurnResult:
    """Plan a turn and return a structured TurnResult.

    Returns a feasible pi-turn or bulb turn for a normal boustrophedon
    reversal, and a feasible straight connector for an aligned same-line
    crossing such as an obstacle-gap. For any other heading combination,
    such as an inter-cell transition whose headings are not roughly 180
    degrees apart, it returns feasible=False with family
    "non_boustrophedon". Callers may additionally set feasible False after
    a headland containment check.
    """
    frame_angle = heading_exit
    R_inv = rotation_matrix(-frame_angle)
    origin = np.array(p_exit)
    local_entry = R_inv @ (np.array(p_entry) - origin)
    d_perp = local_entry[1]

    rel_heading = wrap_angle(heading_entry - heading_exit)
    reverse = abs(abs(rel_heading) - math.pi) < 0.1

    if not reverse:
        # Non-boustrophedon transition. A straight connector is only valid
        # for a same-line obstacle-gap crossing, where the displacement
        # between exit and entry is aligned with the heading. Every other
        # case (inter-cell, mismatched parity) is reported infeasible rather
        # than drawing a diagonal across the field.
        dx = p_entry[0] - p_exit[0]
        dy = p_entry[1] - p_exit[1]
        disp_angle = math.atan2(dy, dx)
        angle_diff = abs(wrap_angle(disp_angle - heading_exit))

        if angle_diff < math.pi / 4:
            # Same-line obstacle-gap crossing: a straight connector is correct.
            wps = _connecting_segment(p_exit, p_entry, heading_entry, vehicle)
            diffs = np.diff(wps[:, :2], axis=0)
            length = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
            return TurnResult(
                waypoints=wps,
                length=length,
                feasible=True,
                family="straight",
            )
        else:
            # Inter-cell or mismatched-parity transition: no diagonal connector.
            exit_wp = np.array([[p_exit[0], p_exit[1], heading_exit]])
            return TurnResult(
                waypoints=exit_wp,
                length=0.0,
                feasible=False,
                family="non_boustrophedon",
                notes=(
                    f"headings not ~180 deg apart "
                    f"(rel_heading={math.degrees(rel_heading):.1f} deg); "
                    f"not a valid boustrophedon transition"
                ),
            )

    family = select_turn_family(d_perp, vehicle.turning_radius)

    wps = plan_turn(p_exit, heading_exit, p_entry, heading_entry, vehicle)

    # Compute arc-length
    diffs = np.diff(wps[:, :2], axis=0)
    length = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))

    return TurnResult(
        waypoints=wps,
        length=length,
        feasible=True,
        family=family,
    )


def plan_turn(
    p_exit: tuple[float, float],
    heading_exit: float,
    p_entry: tuple[float, float],
    heading_entry: float,
    vehicle: VehicleParams,
) -> NDArray[np.float64]:
    """Plan a feasible turn from one scan line to the next.

    Parameters
    ----------
    p_exit : (x, y)
        World-frame endpoint of the current scan line.
    heading_exit : float
        Vehicle heading [rad] at *p_exit* (direction of travel on
        the current scan line).
    p_entry : (x, y)
        World-frame start point of the next scan line.
    heading_entry : float
        Required heading [rad] at *p_entry*.
    vehicle : VehicleParams
        Vehicle physical parameters (turning radius, wp_step, etc.).

    Returns
    -------
    waypoints : ndarray, shape (N, 3)
        Columns ``(x, y, heading)`` in world coordinates.
        First row is p_exit, last row is p_entry.
    """
    # Transform into the local sweep frame: +x aligns with the exit heading,
    # +y is 90 degrees CCW of it.
    frame_angle = heading_exit
    local_exit, local_entry = _to_local(
        p_exit, p_entry, frame_angle,
    )

    d_perp = local_entry[1] - local_exit[1]   # signed perpendicular distance
    d_along = local_entry[0] - local_exit[0]  # longitudinal offset

    # A boustrophedon turn ends pointing the opposite way, so the relative
    # heading should be about 180 degrees.
    rel_heading = wrap_angle(heading_entry - heading_exit)
    reverse = abs(abs(rel_heading) - math.pi) < 0.1

    if not reverse:
        # Same-direction consecutive lines: a plain connecting segment.
        return _connecting_segment(p_exit, p_entry, heading_entry, vehicle)

    # side = +1 puts the next line to the left, -1 to the right.
    side = math.copysign(1.0, d_perp) if abs(d_perp) > 1e-9 else 1.0

    abs_d_perp = abs(d_perp)
    R = vehicle.turning_radius
    wp = vehicle.wp_step

    if abs_d_perp >= 2 * R - _SWITCH_TOL:
        family: Literal["pi", "bulb"] = "pi"
        local_wps = _pi_turn_local(abs_d_perp, d_along, R, side, wp)
    else:
        family = "bulb"
        local_wps = _bulb_turn_local(abs_d_perp, d_along, R, side, wp)

    return _to_world(local_wps, p_exit, frame_angle)


def select_turn_family(
    d_perp: float,
    turning_radius: float,
) -> Literal["pi", "bulb"]:
    """Return which turn family applies for a given perpendicular gap.

    Exposed for testing and reporting.
    """
    if abs(d_perp) >= 2 * turning_radius - _SWITCH_TOL:
        return "pi"
    return "bulb"


# Turn family constructors (local sweep frame)

def _pi_turn_local(
    d_perp: float,
    d_along: float,
    R: float,
    side: float,
    wp_step: float,
) -> NDArray[np.float64]:
    """Construct a pi-turn (arc-line-arc) in the local sweep frame.

    The exit point is at the origin heading along +x, and d_perp is passed in
    positive with its sign carried by side. For a left turn (side = +1):

      Arc 1: centre (0, R), a CCW quarter circle ending at (R, R) heading +y.
      Straight: from (R, R) to (R, d_perp - R), heading +y.
      Arc 2: centre (0, d_perp - R), a CCW quarter circle ending at
             (0, d_perp) heading -x.

    For side = -1 the arcs are mirrored clockwise. A final longitudinal
    segment slides from (0, side*d_perp) to (d_along, side*d_perp).
    """
    s = side  # +1 left, -1 right
    target_y = s * d_perp

    # Arc 1: quarter turn away from the scan direction.
    cx1, cy1 = 0.0, s * R
    theta0_1 = -s * math.pi / 2
    sweep_1 = s * math.pi / 2
    arc1 = make_arc(cx1, cy1, R, theta0_1, sweep_1, wp_step)

    # Straight segment between the arcs (may be zero-length).
    y_arc1_end = s * R
    y_arc2_start = target_y - s * R
    straight_len = abs(y_arc2_start - y_arc1_end)
    if straight_len > 1e-6:
        n_str = max(2, math.ceil(straight_len / wp_step))
        str_x = R * np.ones(n_str)
        str_y = np.linspace(y_arc1_end, y_arc2_start, n_str)
        str_h = (math.pi / 2 if s > 0 else -math.pi / 2) * np.ones(n_str)
        straight = np.column_stack([str_x, str_y, str_h])
    else:
        straight = np.empty((0, 3))

    # Arc 2: quarter turn back toward the scan direction.
    cx2, cy2 = 0.0, target_y - s * R
    theta0_2 = 0.0
    sweep_2 = s * math.pi / 2
    arc2 = make_arc(cx2, cy2, R, theta0_2, sweep_2, wp_step)

    # Assemble omega (drop duplicate junction points)
    parts = [arc1]
    if straight.shape[0] > 0:
        parts.append(straight[1:])        # skip duplicate at junction
    parts.append(arc2[1:])                # skip duplicate at junction
    omega = np.vstack(parts)

    # Longitudinal slide to reach the entry x-coordinate
    omega = _append_straight(omega, d_along, target_y, wp_step)

    return omega


def _bulb_turn_local(
    d_perp: float,
    d_along: float,
    R: float,
    side: float,
    wp_step: float,
) -> NDArray[np.float64]:
    """Construct a bulb turn (extension + 180-degree arc) in the local frame.

    For a left turn (side = +1): extend straight along +x by R to (R, 0),
    sweep a CCW semicircle centred at (R, R) ending at (R, 2R) heading -x,
    then run a straight segment to (d_along, side*d_perp). For side = -1 the
    arc is mirrored clockwise.

    The bulb protrudes 2R perpendicular to the scan line, exceeding d_perp
    when d_perp < 2R. This is acceptable in the headland, where the vehicle
    is already outside the coverage zone.
    """
    s = side
    target_y = s * d_perp

    # Forward extension along the current scan direction (+x).
    ext_len = R
    n_ext = max(2, math.ceil(ext_len / wp_step))
    ext_x = np.linspace(0.0, R, n_ext)
    ext_y = np.zeros(n_ext)
    ext_h = np.zeros(n_ext)
    extension = np.column_stack([ext_x, ext_y, ext_h])

    # Semicircular (180-degree) arc.
    cx, cy = R, s * R
    theta0 = -s * math.pi / 2
    sweep = s * math.pi
    arc = make_arc(cx, cy, R, theta0, sweep, wp_step)

    turn = np.vstack([extension[:-1], arc])

    # Slide from the arc endpoint to the actual entry point.
    turn = _append_straight(turn, d_along, target_y, wp_step)

    return turn


# Frame transforms

def _to_local(
    p_exit: tuple[float, float],
    p_entry: tuple[float, float],
    frame_angle: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Transform exit and entry points into the local sweep frame.

    The local frame has its origin at *p_exit*, with +x aligned to
    *frame_angle* (the exit heading).
    """
    R_inv = rotation_matrix(-frame_angle)
    origin = np.array(p_exit)
    local_exit = np.zeros(2)
    local_entry = R_inv @ (np.array(p_entry) - origin)
    return local_exit, local_entry


def _to_world(
    local_wps: NDArray[np.float64],
    p_exit: tuple[float, float],
    frame_angle: float,
) -> NDArray[np.float64]:
    """Rotate local-frame waypoints back into world coordinates.

    Parameters
    ----------
    local_wps : (N, 3) array of (x_local, y_local, heading_local)
    p_exit : world-frame origin of the local frame
    frame_angle : rotation of the local frame w.r.t. world

    Returns
    -------
    world_wps : (N, 3) array of (x_world, y_world, heading_world)
    """
    R = rotation_matrix(frame_angle)
    origin = np.array(p_exit)

    xy_local = local_wps[:, :2]
    xy_world = (R @ xy_local.T).T + origin

    heading_world = local_wps[:, 2] + frame_angle
    # Wrap headings to (-pi, pi]
    heading_world = (heading_world + math.pi) % (2 * math.pi) - math.pi

    return np.column_stack([xy_world, heading_world])


# Internal helpers

def _append_straight(
    wps: NDArray[np.float64],
    target_x: float,
    target_y: float,
    wp_step: float,
) -> NDArray[np.float64]:
    """Append a straight segment from the last waypoint to (target_x, target_y).

    If the distance is negligible the array is returned unchanged.
    The heading of the straight is derived from the displacement vector.
    """
    last = wps[-1]
    dx = target_x - last[0]
    dy = target_y - last[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return wps

    n = max(2, math.ceil(dist / wp_step))
    seg_x = np.linspace(last[0], target_x, n)
    seg_y = np.linspace(last[1], target_y, n)
    seg_h = np.full(n, math.atan2(dy, dx))
    seg = np.column_stack([seg_x, seg_y, seg_h])

    return np.vstack([wps, seg[1:]])


def _connecting_segment(
    p_start: tuple[float, float],
    p_end: tuple[float, float],
    heading_end: float,
    vehicle: VehicleParams,
) -> NDArray[np.float64]:
    """Simple straight connection for same-direction consecutive lines.

    This handles the non-boustrophedon edge case (e.g. two sub-segments
    on the same scan line separated by an exclusion zone).
    """
    dx = p_end[0] - p_start[0]
    dy = p_end[1] - p_start[1]
    dist = math.hypot(dx, dy)
    n = max(2, math.ceil(dist / vehicle.wp_step))
    x = np.linspace(p_start[0], p_end[0], n)
    y = np.linspace(p_start[1], p_end[1], n)
    h = np.full(n, math.atan2(dy, dx))
    return np.column_stack([x, y, h])
