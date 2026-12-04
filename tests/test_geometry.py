from pathlib import Path

import numpy as np
import pytest

from src.dataset import generate_dataset
from src.geometry import (
    create_defect_mask,
    defect_area,
    defect_centroid,
    defect_orientation_deg,
    expected_pore_area,
    make_grid,
)


@pytest.fixture
def grid():
    return make_grid({"width_mm": 60, "depth_mm": 40, "dx_mm": 0.1, "dz_mm": 0.1})


def specimens():
    return [
        {"id": "D00", "defect_type": "homogeneous"},
        {
            "id": "D01",
            "defect_type": "pore",
            "diameter_mm": 6,
            "center_x_mm": 30,
            "center_z_mm": 20,
        },
        {
            "id": "D02",
            "defect_type": "crack",
            "length_mm": 10,
            "opening_mm": 0.5,
            "center_x_mm": 30,
            "center_z_mm": 20,
            "orientation_deg": 45,
        },
        {
            "id": "D03",
            "defect_type": "delamination",
            "length_mm": 15,
            "opening_mm": 0.5,
            "center_x_mm": 30,
            "center_z_mm": 20,
            "orientation_deg": 0,
        },
    ]


def test_grid_dimensions_and_cell_center_coordinates(grid) -> None:
    assert grid.shape == (400, 600)
    assert np.isclose(grid.x[0], 0.00005)
    assert np.isclose(grid.z[0], 0.00005)


def test_homogeneous_and_pore_area(grid) -> None:
    sample_list = specimens()
    homogeneous = create_defect_mask(sample_list[0], grid)
    pore = create_defect_mask(sample_list[1], grid)
    assert homogeneous.shape == (400, 600)
    assert not homogeneous.any()
    relative_error = abs(defect_area(pore, grid) - expected_pore_area(6)) / expected_pore_area(6)
    assert relative_error < 0.02


def test_defect_centers_and_orientations(grid) -> None:
    samples = specimens()
    for specimen in samples[1:]:
        mask = create_defect_mask(specimen, grid)
        center = defect_centroid(mask, grid)
        assert center is not None
        assert np.allclose(center, (30.0, 20.0), atol=0.1)
    crack_angle = defect_orientation_deg(create_defect_mask(samples[2], grid), grid)
    delamination_angle = defect_orientation_deg(create_defect_mask(samples[3], grid), grid)
    assert crack_angle is not None and abs(crack_angle - 45.0) < 1.0
    assert delamination_angle is not None and min(
        delamination_angle, 180.0 - delamination_angle
    ) < 1.0


def test_geometry_is_reproducible_and_rejects_out_of_domain_defects(grid) -> None:
    specimen = specimens()[2]
    assert np.array_equal(create_defect_mask(specimen, grid), create_defect_mask(specimen, grid))
    invalid = {**specimen, "center_x_mm": 1.0}
    with pytest.raises(ValueError, match="inside"):
        create_defect_mask(invalid, grid)


def test_dataset_export_creates_expected_files(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        """
domain: {width_mm: 60, depth_mm: 40, dx_mm: 0.1, dz_mm: 0.1}
material: {name: aluminum, rho_kg_m3: 2700, E_Pa: 69000000000, nu: 0.33}
specimens:
  - {id: D00, defect_type: homogeneous}
  - {id: D01, defect_type: pore, diameter_mm: 6, center_x_mm: 30, center_z_mm: 20}
  - {id: D02, defect_type: crack, length_mm: 10, opening_mm: 0.5, center_x_mm: 30, center_z_mm: 20, orientation_deg: 45}
  - {id: D03, defect_type: delamination, length_mm: 15, opening_mm: 0.5, center_x_mm: 30, center_z_mm: 20, orientation_deg: 0}
output: {dataset_root: dataset, figures_root: results/figures}
""",
        encoding="utf-8",
    )
    generate_dataset(config)
    for specimen_id in ("D00", "D01", "D02", "D03"):
        assert (tmp_path / "dataset" / "ground_truth" / f"{specimen_id}_mask.npz").is_file()
        maps_path = tmp_path / "dataset" / "material_maps" / f"{specimen_id}_maps.npz"
        assert maps_path.is_file()
        with np.load(maps_path) as data:
            assert data["rho"].shape == (400, 600)
            assert set(("E", "lambda", "mu", "cp", "cs")).issubset(data.files)
        assert (tmp_path / "results" / "figures" / f"{specimen_id}_material_maps.png").is_file()
        assert (tmp_path / "results" / "figures" / f"{specimen_id}_material_maps.svg").is_file()
    assert (tmp_path / "dataset" / "metadata.csv").is_file()
    assert (tmp_path / "dataset" / "config_used.yaml").is_file()
    assert (tmp_path / "results" / "figures" / "geometry_comparison.png").is_file()
    assert (tmp_path / "results" / "figures" / "geometry_comparison.svg").is_file()
