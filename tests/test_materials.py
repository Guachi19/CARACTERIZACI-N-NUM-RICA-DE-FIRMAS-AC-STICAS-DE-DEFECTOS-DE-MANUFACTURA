import numpy as np
import pytest

from src.materials import isotropic_material, material_maps


def test_lame_parameters_and_wave_speeds_match_equations() -> None:
    material = isotropic_material(2700.0, 69e9, 0.33)
    expected_lambda = 69e9 * 0.33 / ((1 + 0.33) * (1 - 2 * 0.33))
    expected_mu = 69e9 / (2 * (1 + 0.33))
    assert np.isclose(material.lambda_lame, expected_lambda)
    assert np.isclose(material.mu, expected_mu)
    assert np.isclose(material.cp, np.sqrt((expected_lambda + 2 * expected_mu) / 2700))
    assert np.isclose(material.cs, np.sqrt(expected_mu / 2700))


def test_property_maps_are_nan_only_in_voids_and_positive_in_solid() -> None:
    material = isotropic_material(2700.0, 69e9, 0.33)
    solid = np.array([[True, False], [True, True]])
    maps = material_maps(solid, material)
    assert set(maps) == {"rho", "E", "lambda", "mu", "cp", "cs"}
    for field in maps.values():
        assert np.isnan(field[0, 1])
        assert np.isfinite(field[solid]).all()
        assert (field[solid] > 0).all()


def test_non_finite_material_constants_are_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        isotropic_material(float("nan"), 69e9, 0.33)
