#!/usr/bin/env python3
"""Step-by-step visual demo of the planner on the same oddly shaped field,
now with two interior obstacles.

Run from Code/ directory:
    PYTHONPATH=. python3 experiments/demo_obstacles.py
"""

# Allow `python examples/<demo>.py` without installing the package
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))

import math

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from shapely.geometry import Point, Polygon, box as shapely_box

from planner.decomposition import decompose_field, is_decomposition_needed
from planner.main import plan_field_route
from planner.obstacles import subtract_obstacles
from planner.ordering import sequence_cells
from planner.scanline_generation import generate_scanlines
from planner.sweep_orientation import find_optimal_sweep_angle


# ── Same field as demo_stepwise.py ────────────────────────────────────
FIELD = Polygon([
    (0, 0), (80, 0), (80, 20), (50, 20),
    (50, 40), (80, 40), (80, 70), (60, 80),
    (20, 75), (0, 50),
])

# Two rectangular interior obstacles (buildings / ponds).
# Rectangles have exactly 4 vertices each → minimal extra decomposition strips.
OBS1 = shapely_box(10, 10, 28, 26)   # lower-left rectangle
OBS2 = shapely_box(54, 46, 72, 62)   # upper-right rectangle
OBSTACLES = [OBS1, OBS2]

SWATH_WIDTH = 10.0
TURN_RADIUS = 5.0


def _draw_field(ax, field, alpha=0.4):
    fx, fy = field.exterior.xy
    ax.fill(fx, fy, color="#d9ecd0", alpha=alpha,
            edgecolor="#1a7a1a", linewidth=2)


def _draw_obstacles(ax, obstacles, label=True):
    for i, obs in enumerate(obstacles):
        ox, oy = obs.exterior.xy
        ax.fill(ox, oy, color="#ff000018", edgecolor="#cc0000",
                linewidth=2, hatch="///",
                label=f"Obstacle {i+1}" if label else None)


def main():
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(
        "Step-by-step Planner Demo — Irregular Concave Field WITH Obstacles",
        fontsize=15, fontweight="bold",
    )

    # ── Precompute once ───────────────────────────────────────────────
    effective_field = subtract_obstacles(FIELD, OBSTACLES)
    best, all_results = find_optimal_sweep_angle(effective_field, SWATH_WIDTH)
    sweep_angle = best.angle
    cells = decompose_field(effective_field, sweep_angle)
    cell_order = sequence_cells(cells, sweep_angle, SWATH_WIDTH)
    result = plan_field_route(FIELD, SWATH_WIDTH, TURN_RADIUS,
                              obstacles=OBSTACLES)

    # ── Step 1: Raw field + obstacles ─────────────────────────────────
    ax = axes[0, 0]
    _draw_field(ax, FIELD, alpha=0.5)
    _draw_obstacles(ax, OBSTACLES, label=True)

    coords = list(FIELD.exterior.coords)[:-1]
    for x, y in coords:
        ax.plot(x, y, "ko", ms=4, zorder=5)

    ax.set_title(
        f"Step 1: Input Field + Obstacles\n"
        f"Field area: {FIELD.area:.0f} m²  |  "
        f"Obs areas: {OBS1.area:.0f}, {OBS2.area:.0f} m²",
        fontsize=10,
    )
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", fontsize=8)

    # ── Step 2: Effective field (obstacles subtracted) + sweep angle ──
    ax = axes[0, 1]
    _draw_field(ax, FIELD, alpha=0.2)
    _draw_obstacles(ax, OBSTACLES, label=False)

    # Draw effective field outline (with holes)
    efx, efy = effective_field.exterior.xy
    ax.plot(efx, efy, "-", color="#0066cc", linewidth=2,
            label="Effective field boundary")
    for ring in effective_field.interiors:
        rx, ry = ring.xy
        ax.fill(rx, ry, color="#ff4400", alpha=0.25,
                edgecolor="#cc0000", linewidth=1.5, linestyle="--")

    # Draw scanlines on effective field
    from planner.scanline_generation import generate_scanlines
    scanlines = generate_scanlines(effective_field, sweep_angle, SWATH_WIDTH)
    for sl in scanlines:
        ax.plot([sl.start[0], sl.end[0]], [sl.start[1], sl.end[1]],
                "-", color="#2196F3", linewidth=1.5, alpha=0.7)

    # Sweep direction arrow
    cx, cy = effective_field.centroid.x, effective_field.centroid.y
    dx = 15 * math.cos(sweep_angle)
    dy = 15 * math.sin(sweep_angle)
    ax.annotate("", xy=(cx + dx, cy + dy), xytext=(cx, cy),
                arrowprops=dict(arrowstyle="->", color="red", lw=2.5))
    ax.text(cx + dx + 2, cy + dy + 2,
            f"sweep\n{math.degrees(sweep_angle):.1f}°",
            fontsize=9, color="red", fontweight="bold")

    ax.set_title(
        f"Step 2: Obstacles Subtracted + Sweep Angle\n"
        f"Best: {math.degrees(sweep_angle):.1f}°  |  "
        f"{best.n_swaths} base swaths  |  {len(all_results)} candidates",
        fontsize=10,
    )
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", fontsize=8)

    # ── Step 3: Decomposition ─────────────────────────────────────────
    ax = axes[0, 2]
    _draw_field(ax, FIELD, alpha=0.15)
    _draw_obstacles(ax, OBSTACLES, label=False)

    cell_cmap = plt.cm.Set2
    for i, cell in enumerate(cells):
        ccx, ccy = cell.polygon.exterior.xy
        ax.fill(ccx, ccy, color=cell_cmap(i % 8), alpha=0.45,
                edgecolor=cell_cmap(i % 8), linewidth=2)
        c = cell.polygon.centroid
        ax.text(c.x, c.y, str(i), fontsize=9, fontweight="bold",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))

    ax.set_title(
        f"Step 3: Strip Decomposition\n"
        f"{len(cells)} cells  |  "
        f"Strip boundaries align with obstacle edges",
        fontsize=10,
    )
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # ── Step 4: Cell sequencing ───────────────────────────────────────
    ax = axes[1, 0]
    _draw_field(ax, FIELD, alpha=0.15)
    _draw_obstacles(ax, OBSTACLES, label=False)

    for i, cell in enumerate(cells):
        ccx, ccy = cell.polygon.exterior.xy
        ax.fill(ccx, ccy, color=cell_cmap(i % 8), alpha=0.3,
                edgecolor=cell_cmap(i % 8), linewidth=1.5)

    for rank, pos in enumerate(cell_order):
        c = cells[pos].polygon.centroid
        ax.text(c.x, c.y, f"#{rank}", fontsize=10, fontweight="bold",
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
        f"Step 4: Cell Sequencing (Greedy NN)\n"
        f"Order: {cell_order}",
        fontsize=10,
    )
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # ── Step 5: Swaths + turns (sub-swaths highlighted) ───────────────
    ax = axes[1, 1]
    _draw_field(ax, FIELD, alpha=0.25)
    _draw_obstacles(ax, OBSTACLES, label=False)

    sw_cmap = plt.cm.tab10
    # Track which swath indices have more than one segment (split by obstacle)
    from collections import Counter
    index_counts = Counter(sw.index for sw in result.swaths)

    for sw in result.swaths:
        c = sw_cmap(sw.index % 10)
        is_split = index_counts[sw.index] > 1
        lw = 3.0 if not is_split else 2.0
        ls = "-" if not is_split else "--"
        ax.plot([sw.start[0], sw.end[0]], [sw.start[1], sw.end[1]],
                ls, color=c, linewidth=lw, solid_capstyle="round")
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

    m = result.metadata
    solid_patch = mpatches.Patch(color="#555555", label="Full swath")
    dashed_line = plt.Line2D([0], [0], color="#555555", linewidth=2,
                             linestyle="--", label="Split sub-swath (obstacle)")
    blue_line = plt.Line2D([0], [0], color="#0066ff", linewidth=1.8,
                           label="Connecting segment")
    red_line = plt.Line2D([0], [0], color="#cc3333", linewidth=1.2,
                          label="Turn (feasible)")
    ax.legend(handles=[solid_patch, dashed_line, blue_line, red_line],
              loc="upper left", fontsize=7)

    ax.set_title(
        f"Step 5: Swaths + Turns\n"
        f"{m['n_swaths']} swath segments  |  "
        f"Infeasible: {m['infeasible_turns']}",
        fontsize=10,
    )
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # ── Step 6: Final assembled route ─────────────────────────────────
    ax = axes[1, 2]

    hx, hy = result.headland_envelope.exterior.xy
    ax.fill(hx, hy, color="#fff3e0", alpha=0.2, edgecolor="#e65100",
            linewidth=1.2, linestyle="--", label="Headland")
    _draw_field(ax, FIELD, alpha=0.25)
    _draw_obstacles(ax, OBSTACLES, label=True)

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
            f"Swaths: {m['n_swaths']} segs\n"
            f"Obstacles: {m['n_obstacles']}\n"
            f"Violations: {m['boundary_violations']}")
    ax.text(0.98, 0.02, info, transform=ax.transAxes,
            fontsize=9, fontfamily="monospace", va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffff0",
                      edgecolor="#999", alpha=0.9))

    ax.set_title(
        f"Step 6: Final Route\n"
        f"Total: {m['total_route_length']:.0f} m  |  "
        f"Color = progress (purple→yellow)",
        fontsize=10,
    )
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    out = "examples/outputs/demo_obstacles.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Figure saved -> {out}")
    plt.show()

    # ── Summary ───────────────────────────────────────────────────────
    from collections import Counter
    index_counts = Counter(sw.index for sw in result.swaths)
    n_split = sum(1 for c in index_counts.values() if c > 1)

    print("\n" + "=" * 60)
    print("  Obstacle Demo Summary")
    print("=" * 60)
    print(f"  Field area:           {FIELD.area:.0f} m²")
    print(f"  Effective area:       {effective_field.area:.0f} m²"
          f"  (removed {FIELD.area - effective_field.area:.0f} m²)")
    print(f"  Obstacles:            {len(OBSTACLES)}")
    print(f"  Sweep angle:          {math.degrees(sweep_angle):.1f}°")
    print(f"  Cells:                {len(cells)}")
    print(f"  Cell order:           {cell_order}")
    print(f"  Swath segments total: {m['n_swaths']}")
    print(f"  Split indices:        {n_split}  "
          f"(sweep offsets split by an obstacle)")
    print(f"  Turns:                {m['n_turns']}")
    print(f"  Route length:         {m['total_route_length']:.1f} m")
    print(f"  Swath distance:       {m['total_swath_length']:.1f} m")
    print(f"  Turn distance:        {m['total_turn_length']:.1f} m")
    print(f"  Boundary violations:  {m['boundary_violations']}")
    print(f"  Infeasible turns:     {m['infeasible_turns']}")
    if m.get("warnings"):
        print("  Warnings:")
        for w in m["warnings"]:
            print(f"    - {w}")
    print("=" * 60)


if __name__ == "__main__":
    main()
