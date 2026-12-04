"""Configuration loading and reproducible stage-1 dataset export."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.geometry import create_defect_mask, make_grid
from src.materials import IsotropicMaterial, isotropic_material, material_maps
from src.visualization import plot_geometry_comparison, plot_material_maps


def load_config(config_path: Path) -> dict[str, Any]:
    """Load a YAML mapping and validate required top-level sections."""
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration file must contain a YAML mapping.")
    for section in ("domain", "material", "specimens", "output"):
        if section not in config:
            raise ValueError(f"Missing required configuration section: {section}")
    if not isinstance(config["specimens"], list) or not config["specimens"]:
        raise ValueError("specimens must be a non-empty list.")
    ids = [str(item.get("id", "")) for item in config["specimens"]]
    if any(not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("Every specimen needs a unique, non-empty id.")
    return config


def _make_material(config: dict[str, Any]) -> IsotropicMaterial:
    data = config["material"]
    return isotropic_material(
        rho=float(data["rho_kg_m3"]),
        youngs_modulus=float(data["E_Pa"]),
        poisson_ratio=float(data["nu"]),
    )


def _metadata_row(
    specimen: dict[str, Any],
    config: dict[str, Any],
    material: IsotropicMaterial,
    mask_path: str,
    maps_path: str,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": specimen["id"],
        "defect_type": specimen["defect_type"],
        "domain_width_mm": config["domain"]["width_mm"],
        "domain_depth_mm": config["domain"]["depth_mm"],
        "dx_mm": config["domain"]["dx_mm"],
        "dz_mm": config["domain"]["dz_mm"],
        "diameter_mm": specimen.get("diameter_mm", ""),
        "length_mm": specimen.get("length_mm", ""),
        "opening_mm": specimen.get("opening_mm", ""),
        "center_x_mm": specimen.get("center_x_mm", ""),
        "center_z_mm": specimen.get("center_z_mm", ""),
        "orientation_deg": specimen.get("orientation_deg", ""),
        "rho_kg_m3": material.rho,
        "E_Pa": material.youngs_modulus,
        "nu": material.poisson_ratio,
        "lambda_Pa": material.lambda_lame,
        "mu_Pa": material.mu,
        "cp_m_s": material.cp,
        "cs_m_s": material.cs,
        "ground_truth_path": mask_path,
        "material_maps_path": maps_path,
    }
    return row


def generate_dataset(config_path: Path) -> list[dict[str, Any]]:
    """Generate masks, solid-only maps, figures, NPZ files, metadata, and config snapshot."""
    config_path = config_path.resolve()
    config = load_config(config_path)
    root = config_path.parent
    dataset_root = root / str(config["output"]["dataset_root"])
    figures_root = root / str(config["output"]["figures_root"])
    ground_truth_dir = dataset_root / "ground_truth"
    material_maps_dir = dataset_root / "material_maps"
    for directory in (
        ground_truth_dir,
        material_maps_dir,
        dataset_root / "signals",
        dataset_root / "reconstructions",
        figures_root,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    grid = make_grid(config["domain"])
    material = _make_material(config)
    masks: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    for specimen in config["specimens"]:
        specimen_id = str(specimen["id"])
        defect_mask = create_defect_mask(specimen, grid)
        solid_mask = ~defect_mask
        maps = material_maps(solid_mask, material)
        masks[specimen_id] = defect_mask

        mask_relative = Path("ground_truth") / f"{specimen_id}_mask.npz"
        maps_relative = Path("material_maps") / f"{specimen_id}_maps.npz"
        np.savez_compressed(
            dataset_root / mask_relative,
            ground_truth=defect_mask.astype(np.uint8),
            x_m=grid.x,
            z_m=grid.z,
        )
        np.savez_compressed(
            dataset_root / maps_relative,
            **maps,
            x_m=grid.x,
            z_m=grid.z,
        )
        plot_material_maps(
            specimen_id,
            defect_mask,
            maps,
            grid,
            material,
            figures_root / f"{specimen_id}_material_maps",
        )
        rows.append(
            _metadata_row(
                specimen,
                config,
                material,
                mask_relative.as_posix(),
                maps_relative.as_posix(),
            )
        )

    plot_geometry_comparison(masks, grid, figures_root / "geometry_comparison")
    metadata_path = dataset_root / "metadata.csv"
    with metadata_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    snapshot_path = dataset_root / "config_used.yaml"
    if config_path != snapshot_path.resolve():
        shutil.copyfile(config_path, snapshot_path)
    return rows
