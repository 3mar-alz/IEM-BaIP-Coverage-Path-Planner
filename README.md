# Coverage Path Planner for Precision Agriculture

A coverage path planner that turns an arbitrary field boundary into a
drivable boustrophedon (back-and-forth) route, respecting a vehicle's
minimum turning radius and avoiding interior obstacles. It optimises the
sweep direction, decomposes concave fields into routable cells, orders the
cells, plans the headland turns, and reports five coverage KPIs.

This repository accompanies the bachelor's thesis "Automated Route Planning for the RH3S Soil Scanner" (University of Groningen, 2026). It contains the
full implementation and the scripts used to reproduce the reported results.

![Planning pipeline](docs/pipeline.pdf)

## Features

- Sweep-angle optimisation — searches the driving direction that
  minimises non-productive travel (Stage 1).
- Boustrophedon decomposition — sweep-frame strip decomposition for
  non-convex fields (Stage 2, inspired by Oksanen & Visala 2009).
- Cell ordering — sequences decomposed cells into one continuous route
  (Stage 3).
- Turn planning — curvature-constrained headland turns within a
  configurable headland width (Stage 4).
- Obstacle handling — subtracts interior no-go zones (lakes, buildings)
  before planning.
- KPI evaluation — coverage %, overlap %, turn efficiency, swath
  spacing consistency, and estimated time per hectare (Stage 5).
- Reproducible validation on public (RPG / BRP) and proprietary (RH3S)
  field datasets.

## Installation

```bash
git clone <repo-url>
cd OmarAlzughayyar_BaIP_CPP
pip install -e .                 # core planner
pip install -e ".[validation]"   # + geopandas, to run the validation studies
```

Requires Python ≥ 3.10. Core dependencies: `numpy`, `shapely`, `matplotlib`
(`geopandas` only for the validation suite).

## Quick start

```python
from shapely.geometry import Polygon
from planner import plan_field_route, compute_kpis, VehicleParams

# Define a field boundary (metres, projected coordinates)
field = Polygon([(0, 0), (200, 0), (200, 120), (0, 120)])

# Plan a coverage route
result = plan_field_route(
    field,
    swath_width=10.0,      # implement / sensor width [m]
    min_turn_radius=5.0,   # vehicle minimum turning radius [m]
)

# The drivable path:
path = result.waypoints          # (N, 2) array of x, y points

# Evaluate coverage quality
kpis = compute_kpis(result, VehicleParams(swath_width=10.0, speed=3.0))
print(kpis)
```

Planning a concave field with an interior obstacle:

```python
field = Polygon([(0, 0), (80, 0), (80, 70), (30, 80), (10, 75), (0, 50)])
lake  = Polygon([(35, 30), (55, 30), (55, 45), (35, 45)])

result = plan_field_route(
    field, swath_width=10.0, min_turn_radius=5.0,
    obstacles=[lake],
    headland_width=12.0,   # turning room beyond the boundary [m]
)
```

## The pipeline

| Stage | Module | Role | Thesis § |
|------:|--------|------|:--------:|
| 1 | `planner/sweep_orientation.py` | Optimal driving (sweep) angle | 3.1 |
| 2 | `planner/decomposition.py` | Concave field → routable cells | 3.2 |
| – | `planner/scanline_generation.py` | Swath lines within a cell | 3.2 |
| 3 | `planner/ordering.py` | Sequence cells into one route | 3.3 |
| 4 | `planner/turns.py` | Curvature-constrained headland turns | 3.4 |
| – | `planner/obstacles.py` | Subtract interior no-go zones | 3.2 |
| 5 | `planner/kpis.py` | Coverage / overlap / length / turns / time | 3.5 |

`planner/main.py` wires the stages together; `planner/geometry.py`,
`planner/config.py`, and `planner/plotting.py` are shared utilities.

## API reference

### `plan_field_route(field_polygon, swath_width, min_turn_radius, *, wp_step=0.9, headland_width=None, obstacles=None, sweep_angle=None) -> RouteResult`

Plans a complete boustrophedon route for an arbitrary (convex or concave)
field.

- `field_polygon` — `shapely` Polygon boundary in a projected (metric) CRS.
- `swath_width` — implement / sensor width [m]; sets the line spacing.
- `min_turn_radius` — vehicle minimum turning radius [m].
- `wp_step` — waypoint spacing for path discretisation [m] (default `0.9`).
- `headland_width` — turning region beyond the boundary [m]; defaults to
  `2 * min_turn_radius`.
- `obstacles` — list of interior obstacle Polygons to avoid.
- `sweep_angle` — fix the driving direction [rad] and skip Stage 1 (useful
  to match a real-world track).

Returns a `RouteResult` with `.waypoints`, `.swaths`, `.turns`,
`.effective_field_polygon`, and `.metadata`.

### `compute_kpis(result, vehicle) -> KPIResult`

Computes the five coverage KPIs from a `RouteResult` and a `VehicleParams`
(only `swath_width` and `speed` are used).

### `VehicleParams(turning_radius=5.0, swath_width=10.0, wp_step=0.9, speed=3.0)`

Vehicle/implement parameter bundle.

## Examples

Runnable, self-contained demos (no external data needed) — each saves a
figure to `examples/outputs/`:

```bash
python examples/demo_stepwise.py     # visualises Stages 1→4 on a concave field
python examples/demo_obstacles.py    # planning around interior obstacles
python examples/demo_three_fields.py # several field shapes side by side
```

## Reproducing the thesis results

The `validation/` directory holds the experiments behind the reported
numbers, organised in two layers:

- `layer1_RH3S/` — comparison against real operator routes on RH3S farm
  fields (planning accuracy, stress tests).
- `layer2_rpg/` and `layer2_brp/` — Monte-Carlo scale-up studies on
  public field registries (French RPG, Dutch BRP).

### Layer 2 RPG (French) — data included

The 40 sampled RPG parcels ship under `validation/layer2_rpg/fields/`
(`boundary.shp` + `metadata.json` per field), so this study reproduces
parcel-for-parcel out of the box:

```bash
python validation/layer2_rpg/run_rpg_monte_carlo.py
```

(The runner can also re-sample fresh parcels from the IGN WFS; the shipped
folder is the exact set used in the thesis.)

### Layer 2 BRP (Dutch) — sampled live from PDOK

The BRP parcels are drawn at run time from the public PDOK crop-parcel API
(`api.pdok.nl/.../brpgewas`); the area-stratified subsample is fixed with
`random_state=42`. The exact 60 parcels behind the thesis numbers are
recorded by their computed KPIs in `validation/layer2_brp/outputs/`
(`results.csv`, `summary.txt`), which ship with this repository.

Because the Dutch crop registry is re-published annually and the initial
fetch order is not pinned, re-running draws a fresh representative sample
rather than the identical parcels — so regenerated KPIs will be close to,
but not bit-for-bit identical to, the frozen thesis results:

```bash
python validation/layer2_brp/run_monte_carlo.py   # needs internet
```

### Layer 1 RH3S data is not included

The RH3S field data is proprietary operator data and is not distributed
with this repository. To reproduce the Layer 1 results, place a local copy of
the dataset and point an environment variable at it:

```bash
export RH3S_DATA_DIR=/path/to/rh3s_metadata   # contains rh3s_set1/, rh3s_set2/
python validation/layer1_RH3S/run_validation.py
```

See `validation/shared/paths.py` for the expected folder layout.

## Citing

If you use this software, please cite the accompanying thesis (see
`CITATION.cff`).

## License

MIT — see `LICENSE`.
