"""Scan-line generation for a given sweep angle (Stage 1).

Generates parallel scan lines across a field polygon at a specified
angle and swath width.  All geometry is constructed in a *local sweep
frame* (scan direction = +x, perpendicular = +y) and rotated back into
world coordinates.

The module deliberately does not handle exclusion-zone subtraction
or boustrophedon direction assignment - those are the responsibility of
higher-level pipeline stages.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from shapely.geometry import LineString, Polygon as ShapelyPolygon, MultiLineString
from shapely import affinity

from planner.geometry import rotation_matrix


# Data structures

@dataclass
class ScanLine:
    """A single scan-line segment clipped to the field boundary.

    Attributes
    ----------
    start : tuple[float, float]
        World-frame (x, y) of the line's start point.
    end : tuple[float, float]
        World-frame (x, y) of the line's end point.
    index : int
        Zero-based line index (0 = first line from the perpendicular
        minimum of the field).
    length : float
        Euclidean length of this segment [m].
    offset : float
        Perpendicular offset in the local sweep frame [m].
        Monotonically increasing with *index*; useful for
        deterministic sweep-order sorting.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    index: int
    length: float
    offset: float = 0.0


# Public API

def generate_scanlines(
    field: ShapelyPolygon,
    sweep_angle: float,
    swath_width: float,
) -> list[ScanLine]:
    """Generate parallel scan lines across *field* at *sweep_angle*.

    Parameters
    ----------
    field : shapely.geometry.Polygon
        The field boundary (may be convex or concave).
    sweep_angle : float
        Sweep direction in world-frame radians (CCW from +x).
        Scan lines run parallel to this direction.
    swath_width : float
        Distance between adjacent scan lines [m].

    Returns
    -------
    scanlines : list[ScanLine]
        Scan-line segments clipped to the field, ordered by increasing
        perpendicular offset (i.e. from the "bottom" of the field in
        the local frame).  A single perpendicular offset may produce
        multiple segments if the field is concave.
    """
    # Rotate into local frame and delegate to the frame-local helper.
    local_field = affinity.rotate(
        field, -math.degrees(sweep_angle), origin=(0.0, 0.0), use_radians=False,
    )
    return _generate_scanlines_from_local(local_field, sweep_angle, swath_width)


def _generate_scanlines_from_local(
    local_field: ShapelyPolygon,
    sweep_angle: float,
    swath_width: float,
) -> list[ScanLine]:
    """Generate scanlines from a polygon already rotated into local sweep frame.

    The polygon must have been rotated by ``-sweep_angle`` about the origin
    so that the sweep direction aligns with +x.  Used internally to avoid
    redundant rotation when the caller already has the rotated polygon
    (e.g. Stage 1 angle evaluation).
    """
    minx, miny, maxx, maxy = local_field.bounds

    # Line y-positions: start half a swath from the bottom, step by swath_width
    y_positions = np.arange(miny + swath_width / 2, maxy + 1e-9, swath_width)

    # Generous x-extent for the clipping lines
    x_lo = minx - 1.0
    x_hi = maxx + 1.0

    R_back = rotation_matrix(sweep_angle)
    scanlines: list[ScanLine] = []

    for idx, y in enumerate(y_positions):
        line = LineString([(x_lo, y), (x_hi, y)])
        clipped = local_field.intersection(line)

        segments = _extract_segments(clipped)
        # Sort segments left-to-right in local frame so that
        # downstream boustrophedon ordering is deterministic.
        segments.sort(key=lambda s: s[0])

        for seg_local in segments:
            # Ensure start.x <= end.x in local frame (canonical direction).
            # The pipeline assigns boustrophedon direction later.
            lx0, ly0, lx1, ly1 = seg_local
            if lx0 > lx1:
                lx0, ly0, lx1, ly1 = lx1, ly1, lx0, ly0

            # Rotate segment endpoints back to world frame
            start_w = _rotate_point(lx0, ly0, R_back)
            end_w = _rotate_point(lx1, ly1, R_back)
            length = math.hypot(end_w[0] - start_w[0], end_w[1] - start_w[1])
            if length < 1e-6:
                continue
            scanlines.append(ScanLine(
                start=start_w,
                end=end_w,
                index=idx,
                length=length,
                offset=float(y),
            ))

    return scanlines


def count_scanline_offsets(
    field: ShapelyPolygon,
    sweep_angle: float,
    swath_width: float,
) -> int:
    """Return the number of perpendicular offsets that actually intersect
    the field (= true swath count).

    This is slightly slower than just counting ``arange`` positions,
    but correct for concave fields where corner offsets may miss the
    polygon entirely.
    """
    local_field = affinity.rotate(
        field, -math.degrees(sweep_angle), origin=(0.0, 0.0), use_radians=False,
    )
    minx, miny, maxx, maxy = local_field.bounds
    y_positions = np.arange(miny + swath_width / 2, maxy + 1e-9, swath_width)
    x_lo, x_hi = minx - 1.0, maxx + 1.0

    count = 0
    for y in y_positions:
        hit = local_field.intersection(LineString([(x_lo, y), (x_hi, y)]))
        if not hit.is_empty:
            count += 1
    return count


def perpendicular_extent(
    field: ShapelyPolygon,
    sweep_angle: float,
) -> float:
    """Return the field's extent perpendicular to *sweep_angle* [m].

    This is the "width" the scan lines must span.  Minimising this
    minimises the swath count for a given swath width.
    """
    local_field = affinity.rotate(
        field, -math.degrees(sweep_angle), origin=(0.0, 0.0), use_radians=False,
    )
    _, miny, _, maxy = local_field.bounds
    return maxy - miny


# Internal helpers

def _extract_segments(
    geom,
) -> list[tuple[float, float, float, float]]:
    """Extract (x0, y0, x1, y1) tuples from a Shapely intersection result.

    The intersection of a line with a polygon may return a LineString,
    MultiLineString, GeometryCollection, or an empty geometry.
    """
    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        coords = list(geom.coords)
        if len(coords) >= 2:
            return [(coords[0][0], coords[0][1], coords[-1][0], coords[-1][1])]
        return []
    if isinstance(geom, MultiLineString):
        result = []
        for ls in geom.geoms:
            coords = list(ls.coords)
            if len(coords) >= 2:
                result.append((coords[0][0], coords[0][1], coords[-1][0], coords[-1][1]))
        return result
    # GeometryCollection - iterate and pick LineStrings
    result = []
    if hasattr(geom, "geoms"):
        for g in geom.geoms:
            result.extend(_extract_segments(g))
    return result


def _rotate_point(
    x: float, y: float, R: NDArray[np.float64],
) -> tuple[float, float]:
    """Apply 2x2 rotation matrix *R* to a single point."""
    p = R @ np.array([x, y])
    return (float(p[0]), float(p[1]))
