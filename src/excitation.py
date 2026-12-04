"""Finite-bandwidth Ricker source definitions for elastodynamic simulations."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.geometry import Grid


@dataclass(frozen=True)
class StressRateSource:
    """Spatially distributed isotropic normal-stress-rate source."""

    profile: NDArray[np.float64]
    frequency_hz: float
    t0_s: float
    amplitude_pa_per_s: float
    x_m: float
    z_m: float


def ricker_wavelet(
    time_s: float | NDArray[np.float64], frequency_hz: float, t0_s: float | None = None
) -> float | NDArray[np.float64]:
    """Return the dimensionless Ricker pulse at time ``time_s``."""
    if not isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("Ricker central frequency must be finite and positive.")
    center_time = 1.5 / frequency_hz if t0_s is None else t0_s
    if not isfinite(center_time) or center_time < 0:
        raise ValueError("Ricker center time must be finite and non-negative.")
    argument = pi * frequency_hz * (np.asarray(time_s) - center_time)
    pulse = (1.0 - 2.0 * argument**2) * np.exp(-(argument**2))
    if np.ndim(time_s) == 0:
        return float(pulse)
    return pulse


def make_stress_rate_source(
    grid: Grid, configuration: dict[str, Any], dtype: np.dtype
) -> StressRateSource:
    """Create a smooth, cell-distributed isotropic stress-rate source."""
    source_type = str(configuration.get("type", "isotropic_stress_rate"))
    if source_type != "isotropic_stress_rate":
        raise ValueError("Only the isotropic_stress_rate source is implemented.")

    frequency_hz = float(configuration["frequency_mhz"]) * 1e6
    amplitude = float(configuration["amplitude_pa_per_s"])
    sigma = float(configuration["sigma_mm"]) * 1e-3
    x0 = float(configuration["x_mm"]) * 1e-3
    z0 = float(configuration["z_mm"]) * 1e-3
    for name, value in (
        ("frequency", frequency_hz),
        ("amplitude", amplitude),
        ("spatial width", sigma),
        ("x position", x0),
        ("z position", z0),
    ):
        if not isfinite(value):
            raise ValueError(f"Source {name} must be finite.")
    if frequency_hz <= 0 or sigma < max(grid.dx, grid.dz):
        raise ValueError("Source frequency must be positive and width at least one cell.")
    if not 0 < x0 < grid.width or not 0 < z0 < grid.depth:
        raise ValueError("Source center must lie strictly inside the domain.")

    xx, zz = np.meshgrid(grid.x, grid.z)
    profile = np.exp(-0.5 * (((xx - x0) / sigma) ** 2 + ((zz - z0) / sigma) ** 2))
    profile = (profile / np.max(profile)).astype(dtype, copy=False)
    return StressRateSource(
        profile=profile,
        frequency_hz=frequency_hz,
        t0_s=float(configuration.get("t0_cycles", 1.5)) / frequency_hz,
        amplitude_pa_per_s=amplitude,
        x_m=x0,
        z_m=z0,
    )
