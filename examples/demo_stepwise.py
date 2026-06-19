#!/usr/bin/env python3
"""Step-by-step visual demo of the planner on an oddly shaped field.

Run from Code/ directory:
    python3 experiments/demo_stepwise.py
"""

# Allow `python examples/<demo>.py` without installing the package
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))

import math

import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import Polygon

from planner.decomposition import decompose_field, is_decomposition_needed
from planner.main import plan_field_route
from planner.ordering import sequence_cells
from planner.scanline_generation import generate_scanlines
from planner.sweep_orientation import find_optimal_sweep_angle


# ── An oddly shaped concave field with a notch ────────────────────────
FIELD = Polygon([
    (0, 0), (80, 0), (80, 20), (50, 20),
    (30, 40), (80, 40), (80, 70), (30, 80),
    (10, 75), (0, 50),
])

SWATH_WIDTH = 10.0
TURN_RADIUS = 5.0


def main():
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Step-by-step Planner Demo — Irregular Concave Field",
                 fontsize=16, fontweight="bold")

    # ── Step 1: Raw field ─────────────────────────────────────────────
    ax = axes[0, 0]
    fx, fy = FIELD.exterior.xy
    ax.fill(fx, fy, color="#d9ecd0", alpha=0.6, edgecolor="#1a7a1a", linewidth=2)

    coords = list(FIELD.exterior.coords)[:-1]
    for i, (x, y) in enumerate(coords):
        ax.plot(x, y, "ko", ms=5, zorder=5)
        ax.annotate(f"({x:.0f},{y:.0f})", (x, y),
                    textcoords="offset points", xytext=(5, 5),
                    fontsize=7, color="#333")

    is_concave = is_decomposition_needed(FIELD)
    ax.set_title(f"Step 1: Input Field\n"
                 f"Concave: {is_concave}  |  Area: {FIELD.area:.0f} m\u00b2",
                 fontsize=11)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # ── Step 2: Sweep angle optimisation ──────────────────────────────
    ax = axes[0, 1]
    best, all_results = find_optimal_sweep_angle(FIELD, SWATH_WIDTH)

    ax.fill(fx, fy, color="#d9ecd0", alpha=0.4, edgecolor="#1a7a1a", linewidth=2)

    scanlines = generate_scanlines(FIELD, best.angle, SWATH_WIDTH)
    for sl in scanlines:
        ax.plot([sl.start[0], sl.end[0]], [sl.start[1], sl.end[1]],
                "-", color="#2196F3", linewidth=1.5, alpha=0.8)

    cx, cy = FIELD.centroid.x, FIELD.centroid.y
    dx = 15 * math.cos(best.angle)
    dy = 15 * math.sin(best.angle)
    ax.annotate("", xy=(cx + dx, cy + dy), xytext=(cx, cy),
                arrowprops=dict(arrowstyle="->", color="red", lw=2.5))
    ax.text(cx + dx + 2, cy + dy + 2,
            f"sweep\n{math.degrees(best.angle):.1f}\u00b0",
            fontsize=9, color="red", fontweight="bold")

    ax.set_title(f"Step 2: Stage 1 \u2014 Sweep Angle\n"
                 f"Best: {math.degrees(best.angle):.1f}\u00b0  |  "
                 f"{best.n_swaths} swaths  |  {len(all_results)} candidates",
                 fontsize=11)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # ── Step 3: Decomposition ─────────────────────────────────────────
    ax = axes[0, 2]
    sweep_angle = best.angle
    cells = decompose_field(FIELD, sweep_angle)

    ax.fill(fx, fy, color="#d9ecd0", alpha=0.2, edgecolor="#1a7a1a", linewidth=2)

    cell_cmap = plt.cm.Set2
    for i, cell in enumerate(cells):
        ccx, ccy = cell.polygon.exterior.xy
        ax.fill(ccx, ccy, color=cell_cmap(i % 8), alpha=0.4,
                edgecolor=cell_cmap(i % 8), linewidth=2)
        c = cell.polygon.centroid
        ax.text(c.x, c.y, str(i), fontsize=10, fontweight="bold",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))

    ax.set_title(f"Step 3: Stage 2 \u2014 Decomposition\n"
                 f"{len(cells)} strip cells", fontsize=11)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # ── Step 4: Cell sequencing ───────────────────────────────────────
    ax = axes[1, 0]
    cell_order = sequence_cells(cells, sweep_angle, SWATH_WIDTH)

    ax.fill(fx, fy, color="#d9ecd0", alpha=0.2, edgecolor="#1a7a1a", linewidth=2)

    for i, cell in enumerate(cells):
        ccx, ccy = cell.polygon.exterior.xy
        ax.fill(ccx, ccy, color=cell_cmap(i % 8), alpha=0.3,
                edgecolor=cell_cmap(i % 8), linewidth=1.5)

    for rank, pos in enumerate(cell_order):
        c = cells[pos].polygon.centroid
        ax.text(c.x, c.y, f"#{rank}", fontsize=11, fontweight="bold",
                ha="center", va="center", color="white",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#d32f2f", alpha=0.9))

    for k in range(len(cell_order) - 1):
        c1 = cells[cell_order[k]].polygon.centroid
        c2 = cells[cell_order[k + 1]].polygon.centroid
        ax.annotate("", xy=(c2.x, c2.y), xytext=(c1.x, c1.y),
                    arrowprops=dict(arrowstyle="->", color="#d32f2f", lw=2,
                                   connectionstyle="arc3,rad=0.15"))

    ax.set_title(f"Step 4: Stage 3 \u2014 Cell Sequencing\n"
                 f"Greedy NN order: {cell_order}", fontsize=11)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # ── Step 5: Boustrophedon swaths + turns ──────────────────────────
    ax = axes[1, 1]
    result = plan_field_route(FIELD, SWATH_WIDTH, TURN_RADIUS)

    ax.fill(fx, fy, color="#d9ecd0", alpha=0.3, edgecolor="#1a7a1a", linewidth=2)

    sw_cmap = plt.cm.tab10
    for sw in result.swaths:
        c = sw_cmap(sw.index % 10)
        ax.plot([sw.start[0], sw.end[0]], [sw.start[1], sw.end[1]],
                "-", color=c, linewidth=3, solid_capstyle="round")
        mx = (sw.start[0] + sw.end[0]) / 2
        my = (sw.start[1] + sw.end[1]) / 2
        ddx = 3 * math.cos(sw.heading)
        ddy = 3 * math.sin(sw.heading)
        ax.annotate("", xy=(mx + ddx, my + ddy), xytext=(mx, my),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.5))

    for tr in result.turns:
        color = "#cc3333" if tr.feasible else "#ff00ff"
        ax.plot(tr.waypoints[:, 0], tr.waypoints[:, 1],
                "-", color=color, linewidth=1.2, alpha=0.7)

    m = result.metadata
    ax.set_title(f"Step 5: Swaths + Turns\n"
                 f"{m['n_swaths']} swaths, {m['n_turns']} turns  |  "
                 f"Infeasible: {m['infeasible_turns']}", fontsize=11)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # ── Step 6: Final assembled route ─────────────────────────────────
    ax = axes[1, 2]

    hx, hy = result.headland_envelope.exterior.xy
    ax.fill(hx, hy, color="#fff3e0", alpha=0.3, edgecolor="#e65100",
            linewidth=1.2, linestyle="--", label="Headland")
    ax.fill(fx, fy, color="#d9ecd0", alpha=0.3, edgecolor="#1a7a1a", linewidth=2)

    wps = result.waypoints
    n = wps.shape[0]
    for i in range(n - 1):
        frac = i / max(1, n - 2)
        color = plt.cm.viridis(frac)
        ax.plot(wps[i:i + 2, 0], wps[i:i + 2, 1], "-", color=color, linewidth=1.5)

    ax.plot(wps[0, 0], wps[0, 1], "o", color="green", ms=12, zorder=6, label="Start")
    ax.plot(wps[-1, 0], wps[-1, 1], "s", color="red", ms=12, zorder=6, label="End")

    info = (f"Route: {m['total_route_length']:.0f} m\n"
            f"Swath: {m['total_swath_length']:.0f} m\n"
            f"Turn: {m['total_turn_length']:.0f} m\n"
            f"Headland: {m['headland_width']:.0f} m\n"
            f"Violations: {m['boundary_violations']}")
    ax.text(0.98, 0.02, info, transform=ax.transAxes,
            fontsize=9, fontfamily="monospace", va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffff0",
                      edgecolor="#999", alpha=0.9))

    ax.set_title(f"Step 6: Final Route\n"
                 f"Total: {m['total_route_length']:.0f} m  |  "
                 f"Color = progress (purple\u2192yellow)", fontsize=11)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    fig.savefig("examples/outputs/demo_stepwise.png", dpi=150,
                bbox_inches="tight")
    print("Figure saved -> examples/outputs/demo_stepwise.png")
    plt.show()

    # ── Print summary ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Step-by-step Summary")
    print("=" * 60)
    print(f"  Field area:          {FIELD.area:.0f} m\u00b2")
    print(f"  Concave:             {is_concave}")
    print(f"  Sweep angle:         {math.degrees(best.angle):.1f}\u00b0")
    print(f"  Candidates tested:   {len(all_results)}")
    print(f"  Cells:               {len(cells)}")
    print(f"  Cell order:          {cell_order}")
    print(f"  Swaths:              {m['n_swaths']}")
    print(f"  Turns:               {m['n_turns']}")
    print(f"  Route length:        {m['total_route_length']:.1f} m")
    print(f"  Swath distance:      {m['total_swath_length']:.1f} m")
    print(f"  Turn distance:       {m['total_turn_length']:.1f} m")
    print(f"  Headland width:      {m['headland_width']:.1f} m")
    print(f"  Boundary violations: {m['boundary_violations']}")
    print(f"  Infeasible turns:    {m['infeasible_turns']}")
    if m.get("warnings"):
        print("  Warnings:")
        for w in m["warnings"]:
            print(f"    - {w}")
    print("=" * 60)


if __name__ == "__main__":
    main()
