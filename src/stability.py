"""CFL and spatial-resolution checks for the explicit elastic solver."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite, sqrt
import warnings

from src.geometry import Grid


@dataclass(frozen=True)
class StabilityResult:
    dt_max: float
    dt: float
    nt: int
    simulated_time: float
    maximum_frequency: float
    shear_points_per_wavelength: float
    longitudinal_points_per_wavelength: float


def assess_stability(
    grid: Grid,
    cp_max: float,
    cs_min: float,
    frequency_hz: float,
    simulation_time_s: float,
    cfl_factor: float,
    bandwidth_factor: float = 2.0,
    minimum_points_per_wavelength: float = 6.0,
    preferred_points_per_wavelength: float = 10.0,
) -> StabilityResult:
    """Validate CFL and the shortest shear/P wavelengths represented by the grid."""
    values = (
        cp_max,
        cs_min,
        frequency_hz,
        simulation_time_s,
        cfl_factor,
        bandwidth_factor,
        minimum_points_per_wavelength,
        preferred_points_per_wavelength,
    )
    if not all(isfinite(value) for value in values):
        raise ValueError("Solver parameters must be finite.")
    if min(cp_max, cs_min, frequency_hz, simulation_time_s, bandwidth_factor) <= 0:
        raise ValueError("Wave speeds, frequency, duration, and bandwidth must be positive.")
    if cs_min > cp_max:
        raise ValueError("Minimum shear speed cannot exceed maximum longitudinal speed.")
    if not 0 < cfl_factor <= 1:
        raise ValueError("CFL factor must lie in (0, 1].")
    if minimum_points_per_wavelength <= 0 or preferred_points_per_wavelength < minimum_points_per_wavelength:
        raise ValueError("Invalid spatial-resolution thresholds.")

    dt_max = 1.0 / (cp_max * sqrt(1.0 / grid.dx**2 + 1.0 / grid.dz**2))
    dt = cfl_factor * dt_max
    maximum_frequency = bandwidth_factor * frequency_hz
    shortest_cell = max(grid.dx, grid.dz)
    shear_ppw = cs_min / (maximum_frequency * shortest_cell)
    longitudinal_ppw = cp_max / (maximum_frequency * shortest_cell)
    if shear_ppw < minimum_points_per_wavelength:
        raise ValueError(
            f"Shear wavelength is under-resolved: {shear_ppw:.2f} points per wavelength "
            f"at {maximum_frequency:g} Hz; minimum is {minimum_points_per_wavelength:g}."
        )
    if shear_ppw < preferred_points_per_wavelength:
        warnings.warn(
            f"Shear wavelength has {shear_ppw:.2f} points at the configured bandwidth; "
            f"{preferred_points_per_wavelength:g} or more is preferred for better accuracy.",
            RuntimeWarning,
            stacklevel=2,
        )

    nt = ceil(simulation_time_s / dt)
    return StabilityResult(
        dt_max=dt_max,
        dt=dt,
        nt=nt,
        simulated_time=nt * dt,
        maximum_frequency=maximum_frequency,
        shear_points_per_wavelength=shear_ppw,
        longitudinal_points_per_wavelength=longitudinal_ppw,
    )
