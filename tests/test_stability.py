import numpy as np
import pytest

from src.geometry import make_grid
from src.materials import isotropic_material
from src.stability import assess_stability


def test_cfl_step_and_iteration_count_match_configured_values() -> None:
    grid = make_grid({"width_mm": 20, "depth_mm": 20, "dx_mm": 0.2, "dz_mm": 0.2})
    material = isotropic_material(2700, 69e9, 0.33)
    result = assess_stability(
        grid, material.cp, material.cs, 0.5e6, 8e-6, 0.7,
        bandwidth_factor=2, minimum_points_per_wavelength=6,
        preferred_points_per_wavelength=8,
    )
    expected_dt_max = 1 / (
        material.cp * np.sqrt(1 / grid.dx**2 + 1 / grid.dz**2)
    )
    assert np.isclose(result.dt_max, expected_dt_max)
    assert np.isclose(result.dt, 0.7 * result.dt_max)
    assert result.nt == int(np.ceil(8e-6 / result.dt))
    assert result.dt <= result.dt_max
    assert result.simulated_time >= 8e-6


def test_rejects_unstable_cfl_and_under_resolved_shear_wavelength() -> None:
    grid = make_grid({"width_mm": 10, "depth_mm": 10, "dx_mm": 0.1, "dz_mm": 0.1})
    material = isotropic_material(2700, 69e9, 0.33)
    arguments = (grid, material.cp, material.cs, 2e6, 10e-6)
    with pytest.raises(ValueError, match="CFL"):
        assess_stability(*arguments, cfl_factor=1.1)
    with pytest.raises(ValueError, match="under-resolved"):
        assess_stability(
            *arguments,
            cfl_factor=0.7,
            bandwidth_factor=8,
            minimum_points_per_wavelength=6,
            preferred_points_per_wavelength=10,
        )


def test_preferred_but_nonmandatory_resolution_is_reported() -> None:
    grid = make_grid({"width_mm": 10, "depth_mm": 10, "dx_mm": 0.1, "dz_mm": 0.1})
    material = isotropic_material(2700, 69e9, 0.33)
    with pytest.warns(RuntimeWarning, match="preferred"):
        result = assess_stability(
            grid, material.cp, material.cs, 2e6, 10e-6, 0.7,
            bandwidth_factor=2,
            minimum_points_per_wavelength=6,
            preferred_points_per_wavelength=10,
        )
    assert result.shear_points_per_wavelength < 10
