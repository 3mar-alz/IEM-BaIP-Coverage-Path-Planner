"""Planner configuration and constants."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VehicleParams:
    """Physical parameters of the coverage vehicle.

    Attributes
    ----------
    turning_radius : float
        Minimum turning radius *R* [m].  Must be > 0.
    swath_width : float
        Effective sensor / implement width [m].  Determines line spacing.
    wp_step : float
        Target waypoint spacing for dense path discretisation [m].
    speed : float
        Operating speed [m/s].  Used for time-per-hectare estimation.
    """

    turning_radius: float = 5.0
    swath_width: float = 10.0
    wp_step: float = 0.9
    speed: float = 3.0
