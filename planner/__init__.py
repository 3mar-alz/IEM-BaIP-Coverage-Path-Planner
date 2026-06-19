"""Coverage path planner for precision agriculture.

A five-stage pipeline that turns a field boundary into a drivable
boustrophedon coverage route:

    1. sweep-angle optimisation   (sweep_orientation)
    2. concave decomposition      (decomposition)
    3. cell ordering              (ordering)
    4. turn planning              (turns)
    5. KPI evaluation            (kpis)

Typical use::

    from shapely.geometry import Polygon
    from planner import plan_field_route, compute_kpis, VehicleParams

    field = Polygon([(0, 0), (200, 0), (200, 120), (0, 120)])
    result = plan_field_route(field, swath_width=10.0, min_turn_radius=5.0)
    kpis = compute_kpis(result, VehicleParams(swath_width=10.0))
"""

from __future__ import annotations

from planner.config import VehicleParams
from planner.main import (
    RouteResult,
    TraversedSwath,
    plan_convex_field_route,
    plan_field_route,
)
from planner.kpis import KPIResult, compute_kpis
from planner.sweep_orientation import SweepResult, find_optimal_sweep_angle
from planner.decomposition import (
    DecomposedCell,
    decompose_field,
    is_decomposition_needed,
)
from planner.ordering import sequence_cells
from planner.scanline_generation import ScanLine, generate_scanlines
from planner.turns import TurnResult, plan_turn_structured

__all__ = [
    "VehicleParams",
    "plan_field_route",
    "plan_convex_field_route",
    "RouteResult",
    "TraversedSwath",
    "compute_kpis",
    "KPIResult",
    "find_optimal_sweep_angle",
    "SweepResult",
    "decompose_field",
    "is_decomposition_needed",
    "DecomposedCell",
    "sequence_cells",
    "generate_scanlines",
    "ScanLine",
    "plan_turn_structured",
    "TurnResult",
]
