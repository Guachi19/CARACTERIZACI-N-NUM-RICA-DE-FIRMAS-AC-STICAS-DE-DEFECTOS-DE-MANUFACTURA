import numpy as np
import pytest

from src.geometry import make_grid
from src.transducers import (
    generate_linear_array,
    positions_to_grid_indices,
    source_for_transducer,
    validate_positions_in_solid,
)


def test_default_array_layout_indices_and_source_activation() -> None:
    grid = make_grid({"width_mm": 60, "depth_mm": 40, "dx_mm": 0.1, "dz_mm": 0.1})
    array = generate_linear_array(
        {"count": 8, "center_x_mm": 30, "depth_mm": 1, "separation_mm": 3},
        {"width_mm": 60, "depth_mm": 40},
    )
    assert array.positions_mm.shape == (8, 2)
    assert np.allclose(np.diff(array.positions_mm[:, 0]), 3)
    assert np.isclose(array.positions_mm[:, 0].mean(), 30)
    indices = positions_to_grid_indices(grid, array.positions_mm)
    assert indices.shape == (8, 2)
    assert np.all(np.abs(grid.z[indices[:, 0]] - 0.001) <= grid.dz / 2 + 1e-12)
    source = {"x_mm": 0, "z_mm": 1, "amplitude_pa_per_s": 1e12}
    activated = source_for_transducer(source, array.positions_mm[3])
    assert activated["x_mm"] == array.positions_mm[3, 0]
    assert source["x_mm"] == 0


def test_array_supports_16_but_rejects_positions_outside_solid() -> None:
    grid = make_grid({"width_mm": 60, "depth_mm": 40, "dx_mm": 0.1, "dz_mm": 0.1})
    configuration = {"count": 16, "center_x_mm": 30, "depth_mm": 1, "separation_mm": 3}
    array = generate_linear_array(configuration, {"width_mm": 60, "depth_mm": 40})
    mask = np.ones(grid.shape, dtype=np.bool_)
    indices = validate_positions_in_solid(grid, mask, array.positions_mm)
    assert indices.shape == (16, 2)
    mask[indices[4, 0], indices[4, 1]] = False
    with pytest.raises(ValueError, match="solid"):
        validate_positions_in_solid(grid, mask, array.positions_mm)
    with pytest.raises(ValueError, match="inside"):
        generate_linear_array(
            {"count": 16, "center_x_mm": 2, "depth_mm": 1, "separation_mm": 3},
            {"width_mm": 60, "depth_mm": 40},
        )
