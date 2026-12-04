"""Linear-array layout and physical-coordinate to grid-index helpers."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.geometry import Grid


@dataclass(frozen=True)
class LinearArray:
    """Linear transducer positions in (x, z) millimeters."""

    positions_mm: NDArray[np.float64]
    center_x_mm: float
    depth_mm: float
    separation_mm: float

    @property
    def count(self) -> int:
        return int(self.positions_mm.shape[0])


def generate_linear_array(
    configuration: dict[str, Any], domain: dict[str, float]
) -> LinearArray:
    """Generate an evenly spaced array centered at the requested x coordinate."""
    count = int(configuration["count"])
    if count not in {4, 8, 16}:
        raise ValueError("Linear-array count must be 4, 8, or 16.")
    center = float(configuration["center_x_mm"])
    depth = float(configuration["depth_mm"])
    separation = float(configuration["separation_mm"])
    if not all(isfinite(v) for v in (center, depth, separation)) or separation <= 0:
        raise ValueError("Array center, depth, and spacing must be finite; spacing must be positive.")
    width = float(domain["width_mm"])
    specimen_depth = float(domain["depth_mm"])
    positions_x = center + (np.arange(count) - (count - 1) / 2.0) * separation
    if (
        np.any(positions_x <= 0)
        or np.any(positions_x >= width)
        or not 0 < depth < specimen_depth
    ):
        raise ValueError("All array elements must lie strictly inside the physical domain.")
    positions = np.column_stack((positions_x, np.full(count, depth))).astype(np.float64)
    return LinearArray(positions, center, depth, separation)


def positions_to_grid_indices(
    grid: Grid, positions_mm: NDArray[np.float64]
) -> NDArray[np.int64]:
    """Map physical (x,z) mm positions to nearest cell-center `(row, column)` indices."""
    positions = np.asarray(positions_mm, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 2 or not np.isfinite(positions).all():
        raise ValueError("Positions must be a finite array with columns (x_mm, z_mm).")
    x_m = positions[:, 0] * 1e-3
    z_m = positions[:, 1] * 1e-3
    if (
        np.any(x_m < 0)
        or np.any(x_m > grid.width)
        or np.any(z_m < 0)
        or np.any(z_m > grid.depth)
    ):
        raise ValueError("A transducer lies outside the physical domain.")
    columns = np.abs(grid.x[None, :] - x_m[:, None]).argmin(axis=1)
    rows = np.abs(grid.z[None, :] - z_m[:, None]).argmin(axis=1)
    return np.column_stack((rows, columns)).astype(np.int64)


def validate_positions_in_solid(
    grid: Grid, solid_mask: NDArray[np.bool_], positions_mm: NDArray[np.float64]
) -> NDArray[np.int64]:
    """Reject transducers whose nearest solid cell is a cavity."""
    if solid_mask.shape != grid.shape:
        raise ValueError("Solid mask shape must match the grid.")
    indices = positions_to_grid_indices(grid, positions_mm)
    if not np.all(solid_mask[indices[:, 0], indices[:, 1]]):
        raise ValueError("Transducer positions must lie in solid cells.")
    return indices


def source_for_transducer(
    excitation: dict[str, Any], position_mm: NDArray[np.float64]
) -> dict[str, Any]:
    """Return a per-emitter source configuration without mutating the shared template."""
    if position_mm.shape != (2,) or not np.isfinite(position_mm).all():
        raise ValueError("A transducer position must contain finite (x,z) millimeters.")
    return {**excitation, "x_mm": float(position_mm[0]), "z_mm": float(position_mm[1])}
