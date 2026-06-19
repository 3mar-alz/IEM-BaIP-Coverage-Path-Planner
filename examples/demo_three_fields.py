#!/usr/bin/env python3
"""Three-field demo — runs the full Stage 1-4 pipeline on three test cases
and saves a 6-panel stepwise figure for each.

Run from Code/ directory:
    PYTHONPATH=. python3 experiments/demo_three_fields.py
"""

# Allow `python examples/<demo>.py` without installing the package
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))

import math

import matplotlib.pyplot as plt
from shapely.geometry import Polygon, box as shapely_box

from planner.decomposition import decompose_field, is_decomposition_needed
from planner.main import plan_field_route
from planner.obstacles import subtract_obstacles
from planner.ordering import sequence_cells
from planner.scanline_generation import generate_scanlines
from planner.sweep_orientation import find_optimal_sweep_angle


# ── Test cases ────────────────────────────────────────────────────────

CASES = [
    {
        "label": "Case 1 — No Obstacles, Convex Rectangle",
        "outfile": "examples/outputs/demo_field_1_no_obstacles.png",
        "field": Polygon([(0, 0), (120, 0), (120, 60), (0, 60)]),
        "obstacles": [],
        "swath_width": 12.0,
        "turn_radius": 5.0,
    },
    {
        "label": "Case 2 — Two Obstacles, L-shaped Field",
        "outfile": "examples/outputs/demo_field_2_two_obstacles.png",
        "field": Polygon([(0, 0), (80, 0), (80, 40), (50, 40), (50, 80), (0, 80)]),
        "obstacles": [
            shapely_box(10, 10, 30, 30),
            shapely_box(10, 50, 30, 70),
        ],
        "swath_width": 10.0,
        "turn_radius": 5.0,
    },
    {
        "label": "Case 3 — Three Obstacles, Irregular Concave Field",
        "outfile": "examples/outputs/demo_field_3_three_obstacles.png",
        "field": Polygon([
            (0, 0), (100, 0), (100, 30), (70, 30),
            (70, 60), (100, 60), (100, 90), (0, 90),
        ]),
        "obstacles": [
            shapely_box(10, 10, 25, 25),
            shapely_box(40, 40, 60, 55),
            shapely_box(75, 65, 90, 80),
        ],
        "swath_width": 10.0,
        "turn_radius": 5.0,
    },
]


# ── Per-case figure renderer ──────────────────────────────────────────

def render_case(case: dict) -> None:
    field      = case["field"]
    obstacles  = case["obstacles"]
    swath_w    = case["swath_width"]
    turn_r     = case["turn_radius"]
    label      = case["label"]
    outfile    = case["outfile"]

    # ── Precompute ────────────────────────────────────────────────────
    effective_field = subtract_obstacles(field, obstacles) if obstacles else field
    best, all_results = find_optimal_sweep_angle(effective_field, swath_w)
    sweep_angle = best.angle

    cells = decompose_field(effective_field, sweep_angle,
                            min_strip_height=swath_w * 0.5)
    cell_order = sequence_cells(cells, sweep_angle, swath_w,
                                obstacles=obstacles or None)
    result = plan_field_route(field, swath_w, turn_r,
                              obstacles=obstacles or None)
    m = result.metadata
    is_concave = is_decomposition_needed(field)

    # ── Drawing helpers ───────────────────────────────────────────────
    def draw_field(ax, alpha=0.6):
        fx, fy = field.exterior.xy
        ax.fill(fx, fy, color="#d9ecd0", alpha=alpha,
                edgecolor="#1a7a1a", linewidth=2)

    def draw_obstacles(ax):
        for i, obs in enumerate(obstacles):
            ox, oy = obs.exterior.xy
            ax.fill(ox, oy, color="#ff000018", edgecolor="#cc0000",
                    linewidth=2, hatch="///",
                    label=f"Obstacle {i + 1}")

    # ── Figure ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f"Step-by-step Planner Demo — {label}",
                 fontsize=15, fontweight="bold")

    cell_cmap = plt.cm.Set2

    # Step 1: Input field + obstacles
    ax = axes[0, 0]
    draw_field(ax, alpha=0.6)
    draw_obstacles(ax)
    coords = list(field.exterior.coords)[:-1]
    for x, y in coords:
        ax.plot(x, y, "ko", ms=5, zorder=5)
        ax.annotate(f"({x:.0f},{y:.0f})", (x, y),
                    textcoords="offset points", xytext=(5, 5),
                    fontsize=7, color="#333")
    ax.set_title(
        f"Step 1: Input Field\n"
        f"Concave: {is_concave}  |  Area: {field.area:.0f} m²  |  "
        f"Obstacles: {len(obstacles)}",
        fontsize=11,
    )
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    if obstacles:
        ax.legend(loc="upper left", fontsize=8)

    # Step 2: Sweep angle
    ax = axes[0, 1]
    draw_field(ax, alpha=0.2)
    draw_obstacles(ax)
    efx, efy = effective_field.exterior.xy
    ax.plot(efx, efy, "-", color="#0066cc", linewidth=1.5,
            label="Effective boundary")
    scanlines = generate_scanlines(effective_field, sweep_angle, swath_w)
    for sl in scanlines:
        ax.plot([sl.start[0], sl.end[0]], [sl.start[1], sl.end[1]],
                "-", color="#2196F3", linewidth=1.5, alpha=0.8)
    cx, cy = effective_field.centroid.x, effective_field.centroid.y
    arrow_len = max(field.bounds[2] - field.bounds[0],
                    field.bounds[3] - field.bounds[1]) * 0.18
    dx = arrow_len * math.cos(sweep_angle)
    dy = arrow_len * math.sin(sweep_angle)
    ax.annotate("", xy=(cx + dx, cy + dy), xytext=(cx, cy),
                arrowprops=dict(arrowstyle="->", color="red", lw=2.5))
    ax.text(cx + dx + 1, cy + dy + 1,
            f"sweep\n{math.degrees(sweep_angle):.1f}°",
            fontsize=9, color="red", fontweight="bold")
    ax.set_title(
        f"Step 2: Stage 1 — Sweep Angle\n"
        f"Best: {math.degrees(sweep_angle):.1f}°  |  "
        f"{best.n_swaths} base swaths  |  {len(all_results)} candidates",
        fontsize=11,
    )
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # Step 3: Decomposition
    ax = axes[0, 2]
    draw_field(ax, alpha=0.2)
    draw_obstacles(ax)
    for i, cell in enumerate(cells):
        ccx, ccy = cell.polygon.exterior.xy
        ax.fill(ccx, ccy, color=cell_cmap(i % 8), alpha=0.4,
                edgecolor=cell_cmap(i % 8), linewidth=2)
        c = cell.polygon.centroid
        ax.text(c.x, c.y, str(i), fontsize=10, fontweight="bold",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2",
                          facecolor="white", alpha=0.8))
    ax.set_title(
        f"Step 3: Stage 2 — Decomposition\n"
        f"{len(cells)} strip cells  (obs. edges = extra boundaries)",
        fontsize=11,
    )
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # Step 4: Cell sequencing
    ax = axes[1, 0]
    draw_field(ax, alpha=0.2)
    draw_obstacles(ax)
    for i, cell in enumerate(cells):
        ccx, ccy = cell.polygon.exterior.xy
        ax.fill(ccx, ccy, color=cell_cmap(i % 8), alpha=0.3,
                edgecolor=cell_cmap(i % 8), linewidth=1.5)
    for rank, pos in enumerate(cell_order):
        c = cells[pos].polygon.centroid
        ax.text(c.x, c.y, f"#{rank}", fontsize=11, fontweight="bold",
                ha="center", va="center", color="white",
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor="#d32f2f", alpha=0.9))
    for k in range(len(cell_order) - 1):
        c1 = cells[cell_order[k]].polygon.centroid
        c2 = cells[cell_order[k + 1]].polygon.centroid
        ax.annotate("", xy=(c2.x, c2.y), xytext=(c1.x, c1.y),
                    arrowprops=dict(arrowstyle="->", color="#d32f2f",
                                   lw=2, connectionstyle="arc3,rad=0.15"))
    ax.set_title(
        f"Step 4: Stage 3 — Cell Sequencing\n"
        f"Greedy NN order: {cell_order}",
        fontsize=11,
    )
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # Step 5: Swaths + turns
    ax = axes[1, 1]
    draw_field(ax, alpha=0.3)
    draw_obstacles(ax)

    from collections import Counter
    index_counts = Counter(sw.index for sw in result.swaths)

    sw_cmap = plt.cm.tab10
    for sw in result.swaths:
        c = sw_cmap(sw.index % 10)
        is_split = index_counts[sw.index] > 1
        ax.plot([sw.start[0], sw.end[0]], [sw.start[1], sw.end[1]],
                "--" if is_split else "-",
                color=c, linewidth=3, solid_capstyle="round")
        mx = (sw.start[0] + sw.end[0]) / 2
        my = (sw.start[1] + sw.end[1]) / 2
        ddx = 3 * math.cos(sw.heading)
        ddy = 3 * math.sin(sw.heading)
        ax.annotate("", xy=(mx + ddx, my + ddy), xytext=(mx, my),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.5))

    for tr in result.turns:
        is_connector = tr.waypoints.shape[0] == 2
        if is_connector:
            ax.plot(tr.waypoints[:, 0], tr.waypoints[:, 1],
                    "-", color="#0066ff", linewidth=1.8, alpha=0.8)
        else:
            color = "#cc3333" if tr.feasible else "#ff00ff"
            ax.plot(tr.waypoints[:, 0], tr.waypoints[:, 1],
                    "-", color=color, linewidth=1.2, alpha=0.7)

    ax.set_title(
        f"Step 5: Swaths + Turns\n"
        f"{m['n_swaths']} swath segs, {m['n_turns']} turns  |  "
        f"Infeasible: {m['infeasible_turns']}",
        fontsize=11,
    )
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # Step 6: Final route
    ax = axes[1, 2]
    hx, hy = result.headland_envelope.exterior.xy
    ax.fill(hx, hy, color="#fff3e0", alpha=0.3, edgecolor="#e65100",
            linewidth=1.2, linestyle="--", label="Headland")
    draw_field(ax, alpha=0.3)
    draw_obstacles(ax)

    wps = result.waypoints
    n = wps.shape[0]
    for i in range(n - 1):
        frac = i / max(1, n - 2)
        color = plt.cm.viridis(frac)
        ax.plot(wps[i:i + 2, 0], wps[i:i + 2, 1],
                "-", color=color, linewidth=1.5)

    ax.plot(wps[0, 0], wps[0, 1], "o", color="green",
            ms=12, zorder=6, label="Start")
    ax.plot(wps[-1, 0], wps[-1, 1], "s", color="red",
            ms=12, zorder=6, label="End")

    info = (f"Route: {m['total_route_length']:.0f} m\n"
            f"Swath: {m['total_swath_length']:.0f} m\n"
            f"Turn:  {m['total_turn_length']:.0f} m\n"
            f"Headland: {m['headland_width']:.0f} m\n"
            f"Violations: {m['boundary_violations']}")
    ax.text(0.98, 0.02, info, transform=ax.transAxes,
            fontsize=9, fontfamily="monospace", va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffff0",
                      edgecolor="#999", alpha=0.9))

    ax.set_title(
        f"Step 6: Final Route\n"
        f"Total: {m['total_route_length']:.0f} m  |  "
        f"Color = progress (purple→yellow)",
        fontsize=11,
    )
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved -> {outfile}")

    # One-line summary
    n_turns = m["n_turns"]
    n_swaths = m["n_swaths"]
    ratio = n_turns / n_swaths if n_swaths else float("nan")
    print(
        f"  [{label}]  area={field.area:.0f} m²  cells={m.get('n_cells', 1)}  "
        f"swaths={n_swaths}  turn/swath={ratio:.2f}  "
        f"infeasible={m['infeasible_turns']}  violations={m['boundary_violations']}"
    )


def main():
    for case in CASES:
        render_case(case)


if __name__ == "__main__":
    main()
