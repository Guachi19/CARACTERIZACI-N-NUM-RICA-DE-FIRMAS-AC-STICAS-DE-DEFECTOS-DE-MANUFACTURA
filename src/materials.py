"""Isotropic elastic material parameters and solid-property maps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class IsotropicMaterial:
    """Material constants in SI units."""

    rho: float
    youngs_modulus: float
    poisson_ratio: float
    lambda_lame: float
    mu: float
    cp: float
    cs: float


def isotropic_material(rho: float, youngs_modulus: float, poisson_ratio: float) -> IsotropicMaterial:
    """Calculate Lamé parameters and bulk/shear wave speeds for an isotropic solid."""
    if not all(np.isfinite(value) for value in (rho, youngs_modulus, poisson_ratio)):
        raise ValueError("Material constants must be finite.")
    if rho <= 0 or youngs_modulus <= 0:
        raise ValueError("Density and Young's modulus must be positive.")
    if not -1.0 < poisson_ratio < 0.5:
        raise ValueError("Poisson's ratio must lie strictly between -1 and 0.5.")

    lam = youngs_modulus * poisson_ratio / (
        (1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio)
    )
    mu = youngs_modulus / (2.0 * (1.0 + poisson_ratio))
    return IsotropicMaterial(
        rho=rho,
        youngs_modulus=youngs_modulus,
        poisson_ratio=poisson_ratio,
        lambda_lame=lam,
        mu=mu,
        cp=float(np.sqrt((lam + 2.0 * mu) / rho)),
        cs=float(np.sqrt(mu / rho)),
    )


def material_maps(
    solid_mask: NDArray[np.bool_], material: IsotropicMaterial
) -> dict[str, FloatArray]:
    """Create physical maps with NaN inside voids; the separate mask remains authoritative."""
    values = {
        "rho": material.rho,
        "E": material.youngs_modulus,
        "lambda": material.lambda_lame,
        "mu": material.mu,
        "cp": material.cp,
        "cs": material.cs,
    }
    maps: dict[str, FloatArray] = {}
    for name, value in values.items():
        field = np.full(solid_mask.shape, value, dtype=np.float64)
        field[~solid_mask] = np.nan
        maps[name] = field
    return maps
