"""Geometry utilities for the coverage path planner.

Provides rotation, coordinate-frame transforms, and arc generation
used across planner stages.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------

def rotation_matrix(angle: float) -> NDArray[np.float64]:
    """Return the 2x2 rotation matrix for *angle* radians (CCW positive)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s],
                     [s,  c]])


def rotate_points(
    xy: NDArray[np.float64],
    angle: float,
    origin: tuple[float, float] = (0.0, 0.0),
) -> NDArray[np.float64]:
    """Rotate an (N, 2) array of points by *angle* around *origin*."""
    R = rotation_matrix(angle)
    ox, oy = origin
    shifted = xy - np.array([ox, oy])
    rotated = (R @ shifted.T).T
    return rotated + np.array([ox, oy])


def wrap_angle(a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------------------
# Arc discretisation
# ---------------------------------------------------------------------------

def make_arc(
    cx: float,
    cy: float,
    radius: float,
    theta_start: float,
    sweep: float,
    wp_step: float,
) -> NDArray[np.float64]:
    """Generate dense waypoints along a circular arc.

    Parameters
    ----------
    cx, cy : float
        Arc centre.
    radius : float
        Arc radius [m].
    theta_start : float
        Start angle on the circle [rad].
    sweep : float
        Angular extent [rad]; positive = CCW, negative = CW.
    wp_step : float
        Target spacing between consecutive waypoints [m].

    Returns
    -------
    waypoints : ndarray, shape (N, 3)
        Columns are (x, y, heading).  Heading is the tangent direction
        of travel along the arc.
    """
    n_pts = max(2, math.ceil(abs(sweep) * radius / wp_step))
    theta = np.linspace(theta_start, theta_start + sweep, n_pts)

    x = cx + radius * np.cos(theta)
    y = cy + radius * np.sin(theta)

    # Tangent direction: derivative of (cos theta, sin theta) is (-sin theta, cos theta).
    # For CW travel (sweep < 0) the tangent is reversed.
    sign = math.copysign(1.0, sweep)
    heading = np.arctan2(sign * np.cos(theta), -sign * np.sin(theta))

    return np.column_stack([x, y, heading])
