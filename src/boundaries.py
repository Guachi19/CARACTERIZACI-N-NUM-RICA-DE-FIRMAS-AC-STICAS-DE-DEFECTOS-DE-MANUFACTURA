"""Absorbing sponge and traction-free outer-boundary operators."""

from __future__ import annotations

from math import isfinite, log

import numpy as np
from numpy.typing import NDArray

from src.geometry import Grid


def sponge_factor(
    grid: Grid,
    shape: tuple[int, int],
    offset_x: float,
    offset_z: float,
    dt: float,
    cp_max: float,
    thickness_cells: int,
    reflection_target: float,
    dtype: np.dtype,
) -> NDArray[np.floating]:
    """Precompute exponential damping for a staggered field location.

    The quadratic sponge is an approximate absorber, not a perfectly matched layer.
    """
    if thickness_cells < 1 or thickness_cells * min(grid.dx, grid.dz) >= min(grid.width, grid.depth) / 2:
        raise ValueError("Sponge thickness must be positive and less than half the domain.")
    if not 0 < reflection_target < 1:
        raise ValueError("Sponge reflection target must lie strictly between zero and one.")
    if not all(isfinite(v) and v > 0 for v in (dt, cp_max)):
        raise ValueError("Time step and maximum wave speed must be finite and positive.")

    layer_width = thickness_cells * min(grid.dx, grid.dz)
    sigma_max = -3.0 * cp_max * log(reflection_target) / (2.0 * layer_width)
    z_coordinates = (np.arange(shape[0]) + offset_z) * grid.dz
    x_coordinates = (np.arange(shape[1]) + offset_x) * grid.dx
    distance_z = np.minimum(z_coordinates, grid.depth - z_coordinates)[:, None]
    distance_x = np.minimum(x_coordinates, grid.width - x_coordinates)[None, :]
    depth_profile = np.maximum(1.0 - distance_z / layer_width, 0.0)
    width_profile = np.maximum(1.0 - distance_x / layer_width, 0.0)
    profile = np.maximum(depth_profile, width_profile)
    return np.exp(-sigma_max * profile**2 * dt).astype(dtype, copy=False)


def build_sponge_factors(
    grid: Grid,
    dt: float,
    cp_max: float,
    thickness_cells: int,
    reflection_target: float,
    dtype: np.dtype,
) -> dict[str, NDArray[np.floating]]:
    """Build damping arrays for normal stresses, shear stress, and both velocities."""
    nz, nx = grid.shape
    return {
        "normal": sponge_factor(
            grid, (nz, nx), 0.5, 0.5, dt, cp_max, thickness_cells, reflection_target, dtype
        ),
        "shear": sponge_factor(
            grid, (nz + 1, nx + 1), 0.0, 0.0, dt, cp_max, thickness_cells, reflection_target, dtype
        ),
        "vx": sponge_factor(
            grid, (nz, nx + 1), 0.0, 0.5, dt, cp_max, thickness_cells, reflection_target, dtype
        ),
        "vz": sponge_factor(
            grid, (nz + 1, nx), 0.5, 0.0, dt, cp_max, thickness_cells, reflection_target, dtype
        ),
    }


def enforce_free_surface(sxz: NDArray[np.floating]) -> None:
    """Set only the shear traction on the four boundary node lines to zero.

    Normal tractions are enforced by odd-reflected ghost stresses in the velocity
    update. Normal stresses are cell-centered and are intentionally not zeroed here.
    """
    sxz[0, :] = 0
    sxz[-1, :] = 0
    sxz[:, 0] = 0
    sxz[:, -1] = 0


def boundary_factors(
    mode: str,
    grid: Grid,
    dt: float,
    cp_max: float,
    thickness_cells: int,
    reflection_target: float,
    dtype: np.dtype,
) -> dict[str, NDArray[np.floating]]:
    """Return unity coefficients for free surfaces or staggered sponge maps."""
    normalized_mode = mode.lower()
    if normalized_mode == "absorbing":
        return build_sponge_factors(
            grid, dt, cp_max, thickness_cells, reflection_target, dtype
        )
    if normalized_mode != "free":
        raise ValueError("Boundary mode must be 'absorbing' or 'free'.")
    nz, nx = grid.shape
    return {
        "normal": np.ones((nz, nx), dtype=dtype),
        "shear": np.ones((nz + 1, nx + 1), dtype=dtype),
        "vx": np.ones((nz, nx + 1), dtype=dtype),
        "vz": np.ones((nz + 1, nx), dtype=dtype),
    }
