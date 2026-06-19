"""Obstacle handling for the coverage path planner.

Provides subtract_obstacles() which removes interior obstacle polygons
from a field boundary, producing the effective scannable area.

Note on sub-swath connecting segments
--------------------------------------
The connecting segments between sub-swaths separated by an obstacle
are planning proxies that identify entry/exit points and traversal
order. Physical navigation around the obstacle is handled at the
vehicle control layer and is outside the scope of this module.
"""

from __future__ import annotations

from shapely.geometry import MultiPolygon, Polygon as ShapelyPolygon
from shapely.ops import unary_union


def subtract_obstacles(
    field: ShapelyPolygon,
    obstacles: list[ShapelyPolygon],
) -> ShapelyPolygon:
    """Remove interior obstacle polygons from a field boundary.

    Parameters
    ----------
    field : ShapelyPolygon
        The full field boundary.
    obstacles : list of ShapelyPolygon
        Interior obstacle polygons (lakes, buildings, no-go zones).
        Each must lie fully inside *field*. Obstacles touching or
        crossing the field boundary are not supported.

    Returns
    -------
    effective_field : ShapelyPolygon
        The field with all obstacle areas removed.  If the result has
        interior holes, scan-line generation will produce multiple
        segments at offsets that cross an obstacle.

    Raises
    ------
    ValueError
        If the result is a MultiPolygon (obstacle touches or crosses the
        field boundary), is empty, or is not a Polygon after subtraction.

    Notes
    -----
    The connecting segments between sub-swaths separated by an obstacle
    are planning proxies that identify entry/exit points and traversal
    order. Physical navigation around the obstacle is handled at the
    vehicle control layer and is outside the scope of this module.
    """
    if not obstacles:
        return field

    combined = unary_union(obstacles)
    result = field.difference(combined)

    if result.is_empty:
        raise ValueError(
            "Obstacle subtraction produced an empty field - "
            "obstacles may cover the entire field area."
        )

    if isinstance(result, MultiPolygon):
        raise ValueError(
            "Obstacle subtraction produced a MultiPolygon - obstacle may touch "
            "or cross the field boundary. Only interior obstacles are supported."
        )

    if not isinstance(result, ShapelyPolygon):
        raise ValueError(
            f"Obstacle subtraction produced unexpected geometry type "
            f"{type(result).__name__}; expected Polygon."
        )

    if not result.is_valid:
        result = result.buffer(0)
        if not isinstance(result, ShapelyPolygon) or result.is_empty:
            raise ValueError(
                "Obstacle subtraction produced an invalid geometry that "
                "could not be repaired."
            )

    return result
