"""Stage 1: sweep direction optimisation.

Selects the sweep angle for covering a field polygon with parallel scan
lines at a given swath width. Candidate angles come from two sources:

- Boundary-edge directions and their normals. The minimum-width direction
  of a convex polygon is perpendicular to one of its edges (the rotating-
  calipers result, Toussaint 1983), so edge-parallel directions are natural
  candidates. Their normals are added to broaden the search on concave
  fields where that property no longer holds. This set is at most
  2 * n_edges angles.
- A uniform angular grid (default 1 deg steps over [0, 180) deg), a safety
  net for concave fields where the edge-aligned minimum need not coincide
  with the overall optimum. It can be disabled to save runtime.

Angles are scored by swath count, since fewer swaths means fewer headland
turns and less non-productive travel (Höffmann et al. 2023). Ties are broken
by total scan-line length, which favours less overlap and tighter coverage.
The score does not model turn cost or headland distance; a richer objective
could replace it without touching the rest of the pipeline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon as ShapelyPolygon

from shapely import affinity

from planner.scanline_generation import (
    generate_scanlines,
    _generate_scanlines_from_local,
    ScanLine,
)


# Data structures

@dataclass
class SweepResult:
    """Evaluation of a single candidate sweep angle.

    Attributes
    ----------
    angle : float
        Sweep angle [rad] (direction of scan lines, CCW from +x).
    n_swaths : int
        Number of distinct perpendicular offsets that actually
        intersect the field.
    total_scan_length : float
        Sum of all clipped scan-line segment lengths [m].
    perp_extent : float
        Field extent perpendicular to the sweep direction [m].
    scanlines : list[ScanLine] | None
        Generated scan lines (populated only for the best angle by
        default, to save memory during the search).
    """

    angle: float
    n_swaths: int
    total_scan_length: float
    perp_extent: float
    scanlines: list[ScanLine] | None = None


def sweep_score(result: SweepResult) -> tuple[int, float]:
    """Return the sort key used to rank candidate angles.

    Scoring rule (minimise lexicographically)
    ------------------------------------------
    1. n_swaths - fewer swaths means fewer headland turns, which
       are typically a major component of non-productive travel
       (Höffmann et al. 2023, section 2).
    2. total_scan_length - among angles with equal swath count,
       prefer shorter total working distance (less overlap / waste).

    Unresolved scientific choices
    -----------------------------
    - This score ignores estimated turn cost and headland distance.
      Once the turn planner (Stage 4) is integrated, an upgraded
      score of the form ``n_swaths * turn_cost + total_scan_length``
      can replace this function without changing the search
      architecture.
    - The dominance of turn count over scan length in the overall
      cost is assumed, not measured.  For very elongated or narrow
      fields, scan length may matter more than swath count.
    """
    return (result.n_swaths, result.total_scan_length)


# Public API

def find_optimal_sweep_angle(
    field: ShapelyPolygon,
    swath_width: float,
    *,
    uniform_step_deg: float = 1.0,
    include_uniform: bool = True,
    include_edges: bool = True,
) -> tuple[SweepResult, list[SweepResult]]:
    """Find the sweep angle that minimises the scoring function.

    Parameters
    ----------
    field : shapely.geometry.Polygon
        Field boundary.
    swath_width : float
        Distance between adjacent scan lines [m].
    uniform_step_deg : float
        Angular resolution of the uniform grid [degrees].
    include_uniform : bool
        Whether to include the uniform angular grid.
    include_edges : bool
        Whether to include boundary-edge directions and normals.

    Returns
    -------
    best : SweepResult
        Best angle found.  ``best.scanlines`` is populated.
    all_results : list[SweepResult]
        Scores for every candidate (scanlines *not* populated).
    """
    candidates = _generate_candidates(
        field,
        uniform_step_deg=uniform_step_deg,
        include_uniform=include_uniform,
        include_edges=include_edges,
    )

    results: list[SweepResult] = []
    for angle in candidates:
        results.append(evaluate_angle(field, angle, swath_width,
                                      keep_scanlines=False))

    results.sort(key=sweep_score)

    best = results[0]
    # Generate and attach scanlines only for the winner
    best.scanlines = generate_scanlines(field, best.angle, swath_width)

    return best, results


def evaluate_angle(
    field: ShapelyPolygon,
    sweep_angle: float,
    swath_width: float,
    *,
    keep_scanlines: bool = True,
) -> SweepResult:
    """Evaluate a single sweep angle.

    Rotates the polygon once into the local sweep frame and reuses
    the rotated geometry for both scanline clipping and perpendicular
    extent computation, avoiding redundant rotation work.
    """
    # Rotate once - reuse for scanline generation and perp extent.
    local_field = affinity.rotate(
        field, -math.degrees(sweep_angle), origin=(0.0, 0.0), use_radians=False,
    )
    _, miny, _, maxy = local_field.bounds
    pe = maxy - miny

    lines = _generate_scanlines_from_local(local_field, sweep_angle, swath_width)
    n_swaths = len(set(sl.index for sl in lines))
    total_len = sum(sl.length for sl in lines)
    return SweepResult(
        angle=sweep_angle,
        n_swaths=n_swaths,
        total_scan_length=total_len,
        perp_extent=pe,
        scanlines=lines if keep_scanlines else None,
    )


# Candidate generation

def edge_directions(field: ShapelyPolygon) -> list[float]:
    """Return unique edge directions and their normals in [0, pi).

    For a polygon with *n* edges this produces at most 2n candidates
    (each edge direction + its perpendicular).  Duplicates (within a
    small tolerance) are removed.

    For convex polygons, the edge directions alone contain the
    swath-count-optimal angle.  Normals are included to improve
    coverage for concave polygons and composite objectives.
    """
    coords = list(field.exterior.coords)
    angles: list[float] = []

    for i in range(len(coords) - 1):
        dx = coords[i + 1][0] - coords[i][0]
        dy = coords[i + 1][1] - coords[i][1]
        if abs(dx) < 1e-12 and abs(dy) < 1e-12:
            continue
        edge_angle = math.atan2(dy, dx)
        # Normalise to [0, pi) - opposite directions are equivalent
        edge_angle = edge_angle % math.pi

        angles.append(edge_angle)
        # Normal (perpendicular)
        normal = (edge_angle + math.pi / 2) % math.pi
        angles.append(normal)

    return _deduplicate_angles(angles)


def _generate_candidates(
    field: ShapelyPolygon,
    *,
    uniform_step_deg: float,
    include_uniform: bool,
    include_edges: bool,
) -> list[float]:
    """Build the set of candidate sweep angles in [0, pi)."""
    angles: list[float] = []

    if include_edges:
        angles.extend(edge_directions(field))

    if include_uniform:
        step_rad = math.radians(uniform_step_deg)
        uniform = np.arange(0.0, math.pi, step_rad).tolist()
        angles.extend(uniform)

    if not angles:
        # Fallback: at least test 0 deg
        angles.append(0.0)

    return _deduplicate_angles(angles)


def _deduplicate_angles(
    angles: list[float],
    tol: float = 1e-6,
) -> list[float]:
    """Remove near-duplicate angles (within *tol* radians)."""
    if not angles:
        return angles
    sorted_a = sorted(set(round(a / tol) * tol for a in angles))
    result = [sorted_a[0]]
    for a in sorted_a[1:]:
        if a - result[-1] > tol:
            result.append(a)
    return result
