"""Cell-centered specimen grids and parameterized idealized discontinuities."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, isfinite, pi, radians, sin
from typing import Any

import numpy as np
from numpy.typing import NDArray


BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Grid:
    """Two-dimensional grid with array order (z, x), represented in SI units."""

    x: FloatArray
    z: FloatArray
    dx: float
    dz: float
    width: float
    depth: float

    @property
    def shape(self) -> tuple[int, int]:
        return (self.z.size, self.x.size)


def make_grid(domain: dict[str, float]) -> Grid:
    """Build a uniform cell-centered grid from millimeter-valued configuration."""
    width = float(domain["width_mm"]) * 1e-3
    depth = float(domain["depth_mm"]) * 1e-3
    dx = float(domain["dx_mm"]) * 1e-3
    dz = float(domain["dz_mm"]) * 1e-3
    if min(width, depth, dx, dz) <= 0:
        raise ValueError("Domain dimensions and grid spacing must be positive.")

    nx_float, nz_float = width / dx, depth / dz
    nx, nz = round(nx_float), round(nz_float)
    if not np.isclose(nx_float, nx) or not np.isclose(nz_float, nz):
        raise ValueError("Domain dimensions must be integer multiples of grid spacing.")
    x = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    z = (np.arange(nz, dtype=np.float64) + 0.5) * dz
    return Grid(x=x, z=z, dx=dx, dz=dz, width=width, depth=depth)


def _finite_positive(specimen: dict[str, Any], key: str) -> float:
    value = float(specimen[key])
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be a finite positive value.")
    return value


def _center(specimen: dict[str, Any], grid: Grid) -> tuple[float, float]:
    x = float(specimen["center_x_mm"]) * 1e-3
    z = float(specimen["center_z_mm"]) * 1e-3
    if not isfinite(x) or not isfinite(z):
        raise ValueError("Defect center coordinates must be finite.")
    return x, z


def _ensure_inside(grid: Grid, x: float, z: float, half_x: float, half_z: float) -> None:
    if (
        x - half_x < 0
        or x + half_x > grid.width
        or z - half_z < 0
        or z + half_z > grid.depth
    ):
        raise ValueError("Configured defect must remain entirely inside the specimen domain.")


def create_defect_mask(specimen: dict[str, Any], grid: Grid) -> BoolArray:
    """Return a boolean defect mask; True means a void/discontinuity."""
    defect_type = str(specimen["defect_type"]).lower()
    mask = np.zeros(grid.shape, dtype=np.bool_)
    if defect_type == "homogeneous":
        return mask

    x0, z0 = _center(specimen, grid)
    xx, zz = np.meshgrid(grid.x, grid.z)
    dx_from_center, dz_from_center = xx - x0, zz - z0

    if defect_type == "pore":
        radius = _finite_positive(specimen, "diameter_mm") * 0.5e-3
        _ensure_inside(grid, x0, z0, radius, radius)
        mask = dx_from_center**2 + dz_from_center**2 <= radius**2
        return mask

    if defect_type not in {"crack", "delamination"}:
        raise ValueError(f"Unsupported defect type: {defect_type}")

    length = _finite_positive(specimen, "length_mm") * 1e-3
    opening = _finite_positive(specimen, "opening_mm") * 1e-3
    angle = float(specimen.get("orientation_deg", 0.0))
    if not isfinite(angle):
        raise ValueError("orientation_deg must be finite.")
    angle_rad = radians(angle)
    along = dx_from_center * cos(angle_rad) + dz_from_center * sin(angle_rad)
    normal = -dx_from_center * sin(angle_rad) + dz_from_center * cos(angle_rad)

    half_x = (abs(cos(angle_rad)) * length + abs(sin(angle_rad)) * opening) / 2.0
    half_z = (abs(sin(angle_rad)) * length + abs(cos(angle_rad)) * opening) / 2.0
    _ensure_inside(grid, x0, z0, half_x, half_z)
    mask = (np.abs(along) <= length / 2.0) & (np.abs(normal) <= opening / 2.0)
    return mask


def defect_area(mask: BoolArray, grid: Grid) -> float:
    """Return pixel-count area in square meters."""
    return float(np.count_nonzero(mask) * grid.dx * grid.dz)


def defect_centroid(mask: BoolArray, grid: Grid) -> tuple[float, float] | None:
    """Return mask centroid (x, z) in millimeters, or None for an empty mask."""
    rows, columns = np.nonzero(mask)
    if rows.size == 0:
        return None
    return float(np.mean(grid.x[columns]) * 1e3), float(np.mean(grid.z[rows]) * 1e3)


def defect_orientation_deg(mask: BoolArray, grid: Grid) -> float | None:
    """Estimate the major-axis orientation in degrees, modulo 180 degrees."""
    rows, columns = np.nonzero(mask)
    if rows.size < 2:
        return None
    points = np.column_stack((grid.x[columns], grid.z[rows]))
    covariance = np.cov(points, rowvar=False)
    eigenvectors = np.linalg.eigh(covariance)[1]
    major = eigenvectors[:, -1]
    return float(np.degrees(np.arctan2(major[1], major[0])) % 180.0)


def expected_pore_area(diameter_mm: float) -> float:
    """Analytic circular pore area in square meters."""
    radius = diameter_mm * 0.5e-3
    return pi * radius**2
