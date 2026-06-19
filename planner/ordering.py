"""Stage 3 - Greedy nearest-neighbour cell sequencing.

Determines the order in which decomposed cells are visited during
route planning.

The literature (e.g. Bähnemann et al.) frames cell sequencing as a
Generalised Travelling Salesman Problem.  This module only provides
a nearest-neighbour greedy approximation based on Euclidean distance
between estimated cell entry/exit points.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from shapely.geometry import LineString as _ShapelyLine, Point as _ShapelyPoint

from planner.decomposition import DecomposedCell
from planner.scanline_generation import generate_scanlines


# Public API

def cell_entry_exit_points(
    cell: DecomposedCell,
    sweep_angle: float,
    swath_width: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Estimate traversal entry and exit points for a cell.

    Generates scanlines and applies boustrophedon assignment to
    determine the start of the first traversed swath (entry) and
    the end of the last traversed swath (exit).

    Parameters
    ----------
    cell : DecomposedCell
        The decomposed cell.
    sweep_angle : float
        Global sweep direction [rad].
    swath_width : float
        Swath width [m].

    Returns
    -------
    entry : ndarray, shape (2,)
        Estimated entry point (x, y).
    exit_ : ndarray, shape (2,)
        Estimated exit point (x, y).

    Raises
    ------
    ValueError
        If the cell produces no scanlines.
    """
    scanlines = generate_scanlines(cell.polygon, sweep_angle, swath_width)
    if not scanlines:
        raise ValueError(
            f"Cell {cell.index} produces no scanlines "
            f"(area={cell.polygon.area:.2f}, swath_width={swath_width})"
        )

    # Avoid circular import - inline the boustrophedon logic.
    # assign_boustrophedon() lives in main.py; we replicate the
    # minimal entry/exit logic here to keep ordering.py independent.
    #
    # Boustrophedon rule: even-indexed swaths travel start->end,
    # odd-indexed swaths travel end->start.
    by_index: dict[int, object] = {}
    for sl in scanlines:
        if sl.index not in by_index:
            by_index[sl.index] = sl
    ordered = [by_index[k] for k in sorted(by_index)]

    first = ordered[0]
    last = ordered[-1]
    last_i = len(ordered) - 1

    # Entry = start of first traversed swath (index 0 -> even -> forward)
    entry = np.array(first.start, dtype=np.float64)

    # Exit = end of last traversed swath
    if last_i % 2 == 0:
        exit_ = np.array(last.end, dtype=np.float64)
    else:
        exit_ = np.array(last.start, dtype=np.float64)

    return entry, exit_


def _obstacle_bypass_cost(
    p_exit: NDArray[np.float64],
    p_entry: NDArray[np.float64],
    obstacles: list | None,
) -> float:
    """Return estimated transition cost between two points.

    If the straight line from *p_exit* to *p_entry* crosses any obstacle
    polygon, the cost is the shorter of the two arc lengths around that
    obstacle's exterior ring.  This penalises sequencing choices that
    require expensive boundary bypasses and guides the greedy NN towards
    routes that avoid obstacle crossings.

    When no obstacle is crossed the cost is plain Euclidean distance.
    """
    euclidean = float(np.linalg.norm(p_exit - p_entry))
    if not obstacles:
        return euclidean

    line = _ShapelyLine([tuple(p_exit), tuple(p_entry)])
    for obs in obstacles:
        if line.crosses(obs):
            ring = obs.exterior
            L = ring.length
            d_exit = ring.project(_ShapelyPoint(tuple(p_exit)))
            d_entry = ring.project(_ShapelyPoint(tuple(p_entry)))
            forward = (d_entry - d_exit) % L
            return min(forward, L - forward)

    return euclidean


def sequence_cells(
    cells: list[DecomposedCell],
    sweep_angle: float,
    swath_width: float,
    obstacles: list | None = None,
) -> list[int]:
    """Order cells using a nearest-neighbour greedy heuristic.

    This is an approximate sequencing method.  It does NOT evaluate
    full turn cost, heading compatibility, or solve a GTSP.

    Parameters
    ----------
    cells : list[DecomposedCell]
        Cells from decompose_field().
    sweep_angle : float
        Global sweep direction [rad].
    swath_width : float
        Swath width [m].
    obstacles : list of ShapelyPolygon, optional
        Obstacle polygons subtracted from the field.  When provided the
        greedy cost function uses obstacle-aware arc-bypass distance
        instead of raw Euclidean distance, producing better sequencing
        when obstacles sit between cells.

    Returns
    -------
    order : list[int]
        Indices into the *input* ``cells`` list giving the
        traversal order.
    """
    if len(cells) <= 1:
        return list(range(len(cells)))

    # Pre-compute entry/exit points and filter out empty cells
    entries: dict[int, NDArray[np.float64]] = {}
    exits: dict[int, NDArray[np.float64]] = {}
    valid_indices: list[int] = []

    for i, cell in enumerate(cells):
        try:
            entry, exit_ = cell_entry_exit_points(cell, sweep_angle, swath_width)
            entries[i] = entry
            exits[i] = exit_
            valid_indices.append(i)
        except ValueError:
            # Cell produces no scanlines - skip it in sequencing.
            # plan_field_route() handles skipped cells separately.
            continue

    if not valid_indices:
        return []

    # Pre-compute centroids in the local sweep frame for tie-breaking.
    # Rotate centroid by -sweep_angle to get local-frame coordinates.
    cos_a = math.cos(-sweep_angle)
    sin_a = math.sin(-sweep_angle)
    local_cx: dict[int, float] = {}
    for i in valid_indices:
        c = cells[i].polygon.centroid
        local_cx[i] = cos_a * c.x + sin_a * c.y  # rotated x-component

    # Start cell: lowest y_lo, tie-break by lowest centroid x in
    # sweep frame, then by input position.
    def _start_key(i: int) -> tuple[float, float, int]:
        return (cells[i].y_lo, local_cx[i], i)

    order: list[int] = []
    remaining = set(valid_indices)

    start = min(remaining, key=_start_key)
    order.append(start)
    remaining.remove(start)

    # Greedy nearest-neighbour (obstacle-aware cost when obstacles given)
    while remaining:
        current_exit = exits[order[-1]]

        def _greedy_key(i: int, _exit=current_exit) -> tuple[float, float, float, int]:
            dist = _obstacle_bypass_cost(_exit, entries[i], obstacles)
            return (abs(cells[i].y_lo - cells[order[-1]].y_lo), dist, local_cx[i], i)

        nxt = min(remaining, key=_greedy_key)
        order.append(nxt)
        remaining.remove(nxt)

    return order
