"""Visualisation utilities for the coverage path planner."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from shapely.geometry import Polygon as ShapelyPolygon

from planner.scanline_generation import ScanLine
from planner.sweep_orientation import SweepResult


def plot_sweep_result(
    field: ShapelyPolygon,
    result: SweepResult,
    *,
    ax: plt.Axes | None = None,
    show_direction_arrow: bool = True,
    title: str | None = None,
) -> plt.Axes:
    """Plot a field polygon with its scan lines for a given sweep result.

    Parameters
    ----------
    field : ShapelyPolygon
        Field boundary.
    result : SweepResult
        Must have ``scanlines`` populated.
    ax : Axes, optional
        Matplotlib axes to draw on.  Created if *None*.
    show_direction_arrow : bool
        Draw an arrow indicating the sweep direction.
    title : str, optional
        Custom title.  A default is generated if *None*.

    Returns
    -------
    ax : Axes
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(8, 7))

    # Field boundary
    fx, fy = field.exterior.xy
    ax.fill(fx, fy, color="#d9ecd0", alpha=0.45, edgecolor="#1a7a1a",
            linewidth=2, label="Field boundary")

    # Scan lines
    assert result.scanlines is not None, "SweepResult.scanlines is None"
    cmap = plt.cm.viridis
    n_offsets = result.n_swaths
    for sl in result.scanlines:
        colour = cmap(sl.index / max(n_offsets - 1, 1))
        ax.plot([sl.start[0], sl.end[0]],
                [sl.start[1], sl.end[1]],
                "-", color=colour, linewidth=2.0, solid_capstyle="round")
        # Small dot at the canonical start (smaller local-x end)
        ax.plot(sl.start[0], sl.start[1], "o", color=colour, ms=4, zorder=5)

    # Dummy artist for the legend
    ax.plot([], [], "-", color=cmap(0.5), linewidth=2.0,
            label=f"Scan lines ({len(result.scanlines)} seg, "
                  f"{n_offsets} swaths)")

    # Sweep-direction arrow
    if show_direction_arrow:
        cx, cy = field.centroid.x, field.centroid.y
        # Arrow length = 15 % of the field's bounding-box diagonal
        bx0, by0, bx1, by1 = field.bounds
        diag = math.hypot(bx1 - bx0, by1 - by0)
        arrow_len = 0.15 * diag
        dx = arrow_len * math.cos(result.angle)
        dy = arrow_len * math.sin(result.angle)
        ax.annotate(
            "",
            xy=(cx + dx, cy + dy), xytext=(cx - dx, cy - dy),
            arrowprops=dict(arrowstyle="-|>", color="#cc3333",
                            lw=2.2, mutation_scale=16),
        )
        ax.text(cx + dx * 1.15, cy + dy * 1.15,
                f"{math.degrees(result.angle):.1f}\u00b0",
                color="#cc3333", fontsize=11, fontweight="bold",
                ha="center", va="center")

    # Annotation box
    info = (f"Angle: {math.degrees(result.angle):.2f}\u00b0\n"
            f"Swaths: {result.n_swaths}\n"
            f"Total scan: {result.total_scan_length:.0f} m\n"
            f"Perp extent: {result.perp_extent:.1f} m")
    ax.text(0.98, 0.02, info, transform=ax.transAxes,
            fontsize=9, fontfamily="monospace", va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffff0",
                      edgecolor="#999999", alpha=0.9))

    # Cosmetics
    ax.set_aspect("equal")
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    if title is None:
        title = (f"Stage 1 - Sweep at {math.degrees(result.angle):.1f}\u00b0  "
                 f"({result.n_swaths} swaths)")
    ax.set_title(title, fontsize=12)
    ax.legend(loc="upper left", fontsize=9)

    return ax


def plot_angle_landscape(
    all_results: list[SweepResult],
    best: SweepResult,
    *,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot swath count and scan length vs. candidate angle.

    Useful for verifying the scoring landscape is smooth and the
    optimum is credible.
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(8, 3.5))

    angles_deg = [math.degrees(r.angle) for r in all_results]
    n_swaths = [r.n_swaths for r in all_results]
    scan_lens = [r.total_scan_length for r in all_results]

    colour1 = "#2166ac"
    ax.scatter(angles_deg, n_swaths, s=10, color=colour1, alpha=0.6, zorder=3)
    ax.set_xlabel("Sweep angle [\u00b0]")
    ax.set_ylabel("Swath count", color=colour1)
    ax.tick_params(axis="y", labelcolor=colour1)

    ax2 = ax.twinx()
    colour2 = "#b2182b"
    ax2.scatter(angles_deg, scan_lens, s=6, color=colour2, alpha=0.4, zorder=2)
    ax2.set_ylabel("Total scan length [m]", color=colour2)
    ax2.tick_params(axis="y", labelcolor=colour2)

    # Mark the best
    ax.axvline(math.degrees(best.angle), color="#333333", ls="--", lw=1.2,
               label=f"Best: {math.degrees(best.angle):.1f}\u00b0")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Stage 1 - Scoring landscape", fontsize=12)
    ax.grid(True, linewidth=0.3, alpha=0.4)

    return ax
