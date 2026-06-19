"""Stage 5 - KPI evaluation for the coverage path planner.

Five KPIs:
  1. coverage_pct        - % of effective field area covered by >=1 swath buffer
  2. overlap_pct         - % of swath-buffered area that is double-covered
  3. turn_efficiency     - turn_length / total_route_length  (lower = more productive)
  4. spacing_cv          - coefficient of variation of perpendicular swath spacing
  5. time_per_ha_min     - estimated minutes per hectare at vehicle speed
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString as ShapelyLineString
from shapely.ops import unary_union

from planner.config import VehicleParams
from planner.main import RouteResult


@dataclass
class KPIResult:
    # In concave fields with boustrophedon decomposition, corner areas near
    # cell boundaries may not be reached by any swath buffer, causing
    # coverage_pct < 100 even with zero obstacles. This is a known limitation
    # of strip decomposition and should be reported as such.
    coverage_pct: float        # 0-100
    overlap_pct: float         # 0-100
    turn_efficiency: float     # 0-1
    spacing_cv: float | None   # None if fewer than 2 parallel swath pairs
    time_per_ha_min: float
    field_area_ha: float       # reference, not a performance metric


def compute_kpis(result: RouteResult, vehicle: VehicleParams) -> KPIResult:
    """Compute all five KPIs for a planned route.

    Parameters
    ----------
    result : RouteResult
        Output of plan_field_route() or plan_convex_field_route().
    vehicle : VehicleParams
        Vehicle parameters - only speed and swath_width are used here.

    Returns
    -------
    KPIResult
    """
    swath_width = result.metadata.get("swath_width", vehicle.swath_width)
    effective_poly = result.effective_field_polygon

    # 1 & 2. Coverage and overlap
    buffers = []
    for sw in result.swaths:
        line = ShapelyLineString([sw.start, sw.end])
        buf = line.buffer(swath_width / 2, cap_style="flat")
        buffers.append(buf)

    if buffers and effective_poly.area > 0:
        union = unary_union(buffers)
        clipped = union.intersection(effective_poly)
        coverage_pct = min(100.0, clipped.area / effective_poly.area * 100)

        raw_area = sum(b.area for b in buffers)
        # Note: overlap_pct includes coverage overlap at cell-boundary seams in
        # decomposed fields. This is partly an artefact of the decomposition -
        # swath buffers from adjacent cells overlap along their shared edge even
        # though the vehicle only passes once per side. Treat with caution for
        # multi-cell routes.
        if union.area > 0:
            overlap_pct = max(0.0, (raw_area - union.area) / union.area * 100)
        else:
            overlap_pct = 0.0
    else:
        coverage_pct = 0.0
        overlap_pct = 0.0

    # 3. Turn efficiency
    total_route_length = result.metadata.get("total_route_length", 0.0)
    total_turn_length = result.metadata.get("total_turn_length", 0.0)

    if total_route_length > 0:
        turn_efficiency = max(0.0, min(1.0, total_turn_length / total_route_length))
    else:
        turn_efficiency = 0.0

    # 4. Spacing CV
    distances: list[float] = []
    swaths = result.swaths
    for i in range(len(swaths) - 1):
        s_i = swaths[i]
        s_j = swaths[i + 1]
        heading_diff = abs(s_i.heading - s_j.heading)
        # Normalise to [0, pi]
        heading_diff = heading_diff % math.pi
        if heading_diff > math.pi / 2:
            heading_diff = math.pi - heading_diff
        if heading_diff < 0.1:
            mid_i = ((s_i.start[0] + s_i.end[0]) / 2,
                     (s_i.start[1] + s_i.end[1]) / 2)
            mid_j = ((s_j.start[0] + s_j.end[0]) / 2,
                     (s_j.start[1] + s_j.end[1]) / 2)
            dx = mid_j[0] - mid_i[0]
            dy = mid_j[1] - mid_i[1]
            h = s_i.heading
            perp_dist = abs(dx * (-math.sin(h)) + dy * math.cos(h))
            if 0.1 < perp_dist < 1.2 * swath_width:
                distances.append(perp_dist)

    if len(distances) < 2:
        spacing_cv = None
    else:
        arr = np.array(distances)
        mean = float(np.mean(arr))
        spacing_cv = float(np.std(arr) / mean) if mean > 0 else 0.0

    # 5. Time per hectare
    field_area_ha = effective_poly.area / 10000.0

    if total_route_length > 0 and vehicle.speed > 0 and field_area_ha > 0:
        total_seconds = total_route_length / vehicle.speed
        total_minutes = total_seconds / 60.0
        time_per_ha_min = total_minutes / field_area_ha
    else:
        time_per_ha_min = 0.0

    return KPIResult(
        coverage_pct=coverage_pct,
        overlap_pct=overlap_pct,
        turn_efficiency=turn_efficiency,
        spacing_cv=spacing_cv,
        time_per_ha_min=time_per_ha_min,
        field_area_ha=field_area_ha,
    )
