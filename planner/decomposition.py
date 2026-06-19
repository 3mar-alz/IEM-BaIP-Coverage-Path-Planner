"""Stage 2 - Sweep-frame strip decomposition for concave fields.

Decomposes a field polygon into simpler strip-bounded polygonal cells
by slicing at vertex y-coordinates in the local sweep frame.  This is
a strip decomposition inspired by the trapezoidal decomposition
described in Oksanen & Visala (2009), adapted for use with a single
fixed sweep angle determined globally for the full field.

The decomposition enables the existing convex-field Stage 1->4
machinery to be applied independently to each cell.

References
----------
- Oksanen, T. & Visala, A. (2009). Coverage path planning algorithms
  for agricultural field machines. J. Field Robotics, 26(8), 651-668.
  (Background motivation for split/merge trapezoidal-style
  decomposition and fixed driving direction search.  This
  implementation does NOT reproduce the exact literature method.)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import Polygon as ShapelyPolygon, box, MultiPolygon
from shapely import affinity


# Data structures

@dataclass
class DecomposedCell:
    """A single cell from the strip decomposition.

    Attributes
    ----------
    polygon : ShapelyPolygon
        Cell boundary in world coordinates.
    index : int
        Strip order index (0 = bottom-most strip in the sweep frame).
    y_lo : float
        Lower y-bound in the local sweep frame.
    y_hi : float
        Upper y-bound in the local sweep frame.
    """

    polygon: ShapelyPolygon
    index: int
    y_lo: float
    y_hi: float


# Public API

def decompose_field(
    field: ShapelyPolygon,
    sweep_angle: float,
    min_strip_height: float = 0.0,
) -> list[DecomposedCell]:
    """Decompose a field into sweep-frame strip cells.

    Algorithm:
    1. Rotate the field into the local sweep frame (sweep dir = +x).
    2. Collect and sort y-coordinates of all exterior vertices and
       interior ring vertices (obstacle hole edges).
    3. For each consecutive pair of y-values, clip the rotated field
       to that horizontal strip.
    4. Retain polygonal components with area > 1e-6 m^2.
    5. Rotate retained cells back to world coordinates.
    6. Return cells ordered from bottom to top in the sweep frame.

    Parameters
    ----------
    field : ShapelyPolygon
        The full field boundary (may be concave).
    sweep_angle : float
        Global sweep direction [rad] (from Stage 1).
    min_strip_height : float, optional
        Strips narrower than this value (in sweep-frame y-coords, i.e.
        perpendicular to the sweep direction) are discarded before cells
        are returned.  Default 0.0 preserves prior behaviour except for
        the existing 1e-6 numerical floor.  Passing ``swath_width * 0.5``
        from the caller suppresses obstacle-driven sliver cells that are
        too narrow to host any swath, reducing decomposition fragmentation
        without losing coverage.

    Returns
    -------
    cells : list[DecomposedCell]
        Strip cells in bottom-to-top order.
    """
    # 1. Rotate field into local sweep frame
    angle_deg = -math.degrees(sweep_angle)
    local_field = affinity.rotate(field, angle_deg, origin=(0.0, 0.0), use_radians=False)

    # 2. Collect y-coordinates of exterior vertices only.
    # Interior ring (obstacle hole) vertices are intentionally excluded:
    # the holes are already subtracted from local_field, so each strip
    # clipped against the holed geometry automatically excludes the
    # obstacle area.  Including interior y-coords would add extra strip
    # boundaries at every obstacle edge, fragmenting the field into many
    # small cells without any coverage benefit.
    y_coords = [pt[1] for pt in local_field.exterior.coords]

    # 3. Sort and deduplicate with tolerance
    y_coords = sorted(set(y_coords))
    y_coords = _deduplicate_sorted(y_coords, tol=1e-6)

    if len(y_coords) < 2:
        # Degenerate - return the whole field as a single cell
        return [DecomposedCell(polygon=field, index=0,
                              y_lo=y_coords[0] if y_coords else 0.0,
                              y_hi=y_coords[0] if y_coords else 0.0)]

    # Bounding box x-extent for clipping
    minx, _, maxx, _ = local_field.bounds

    # 4. Clip to each horizontal strip
    cells: list[DecomposedCell] = []
    cell_idx = 0

    for i in range(len(y_coords) - 1):
        y_lo = y_coords[i]
        y_hi = y_coords[i + 1]

        if y_hi - y_lo < max(1e-6, min_strip_height):
            continue

        strip = box(minx - 1.0, y_lo, maxx + 1.0, y_hi)
        clipped = local_field.intersection(strip)

        if clipped.is_empty:
            continue

        # Extract polygonal components
        polygons = _extract_polygons(clipped)

        for poly in polygons:
            if poly.area < 1e-6:
                continue

            # Minimal validity repair
            if not poly.is_valid:
                poly = poly.buffer(0)
                if not isinstance(poly, ShapelyPolygon) or poly.is_empty:
                    continue

            # 5. Rotate back to world coordinates
            world_poly = affinity.rotate(poly, -angle_deg, origin=(0.0, 0.0), use_radians=False)

            cells.append(DecomposedCell(
                polygon=world_poly,
                index=cell_idx,
                y_lo=y_lo,
                y_hi=y_hi,
            ))
            cell_idx += 1

    return cells


def is_decomposition_needed(field: ShapelyPolygon) -> bool:
    """Return True if the field is non-convex and should be decomposed.

    Uses cross-product sign consistency on exterior vertices to
    determine convexity.
    """
    coords = list(field.exterior.coords)
    n = len(coords) - 1  # last == first in Shapely
    if n < 3:
        return False

    sign = None
    for i in range(n):
        x0, y0 = coords[i]
        x1, y1 = coords[(i + 1) % n]
        x2, y2 = coords[(i + 2) % n]
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if abs(cross) < 1e-10:
            continue  # collinear - skip
        if sign is None:
            sign = cross > 0
        elif (cross > 0) != sign:
            return True  # non-convex
    return False


# Internal helpers

def _deduplicate_sorted(values: list[float], tol: float) -> list[float]:
    """Remove near-duplicate values from a sorted list."""
    if not values:
        return values
    result = [values[0]]
    for v in values[1:]:
        if v - result[-1] > tol:
            result.append(v)
    return result


def _extract_polygons(geom) -> list[ShapelyPolygon]:
    """Extract Polygon instances from a geometry result.

    Handles Polygon, MultiPolygon, and GeometryCollection.
    Ignores lines, points, and other non-polygonal members.
    """
    if geom.is_empty:
        return []
    if isinstance(geom, ShapelyPolygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    # GeometryCollection
    if hasattr(geom, "geoms"):
        result = []
        for g in geom.geoms:
            if isinstance(g, ShapelyPolygon):
                result.append(g)
            elif isinstance(g, MultiPolygon):
                result.extend(g.geoms)
        return result
    return []
