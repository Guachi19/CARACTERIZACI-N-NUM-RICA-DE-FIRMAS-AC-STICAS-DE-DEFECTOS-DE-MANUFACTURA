"""Stage-2 orchestration, stage-1 input checks, and result persistence."""

from __future__ import annotations

import csv
import json
import shutil
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.dataset import load_config
from src.fdtd import first_threshold_arrival, run_fdtd
from src.geometry import make_grid
from src.materials import isotropic_material
from src.stability import assess_stability
from src.visualization import plot_simulation_results


def _validate_stage1_case(
    dataset_root: Path,
    case: str,
    grid_shape: tuple[int, int],
    x_m: np.ndarray,
    z_m: np.ndarray,
    expected_maps: dict[str, float],
) -> None:
    mask_path = dataset_root / "ground_truth" / f"{case}_mask.npz"
    maps_path = dataset_root / "material_maps" / f"{case}_maps.npz"
    if not mask_path.is_file() or not maps_path.is_file():
        raise FileNotFoundError(
            f"Missing stage-1 files for {case}; run `python main.py --stage 1 --config "
            "<your-config.yaml>` first."
        )
    with np.load(mask_path) as data:
        mask_values = data["ground_truth"]
        if not np.array_equal(data["x_m"], x_m) or not np.array_equal(data["z_m"], z_m):
            raise ValueError(f"{mask_path} coordinates do not match the configured grid.")
    if mask_values.shape != grid_shape or not np.isin(mask_values, (0, 1)).all():
        raise ValueError(f"{mask_path} has an invalid shape or non-binary values.")
    if np.any(mask_values):
        raise NotImplementedError(
            f"{case} contains a solid-vacuum discontinuity. FDTD interface conditions "
            "are not implemented or validated; only homogeneous D00 is currently supported."
        )
    with np.load(maps_path) as data:
        for field in ("rho", "E", "lambda", "mu", "cp", "cs"):
            values = data[field]
            if (
                values.shape != grid_shape
                or not np.isfinite(values).all()
                or np.any(values <= 0)
                or not np.allclose(values, expected_maps[field])
            ):
                raise ValueError(f"{maps_path} contains invalid solid-only map '{field}'.")
        if not np.array_equal(data["x_m"], x_m) or not np.array_equal(data["z_m"], z_m):
            raise ValueError(f"{maps_path} coordinates do not match the configured grid.")


def run_stage2(config_path: Path, case: str | None = None) -> dict[str, Any]:
    """Run one validated homogeneous case and persist fields, signals, and diagnostics."""
    config_path = config_path.resolve()
    root = config_path.parent
    config = load_config(config_path)
    selected_case = case or "D00"
    specimen_ids = {str(item["id"]): item for item in config["specimens"]}
    if selected_case not in specimen_ids:
        raise ValueError(f"Unknown case {selected_case!r}; configured IDs: {', '.join(specimen_ids)}")
    specimen = specimen_ids[selected_case]
    if str(specimen["defect_type"]).lower() != "homogeneous":
        raise NotImplementedError(
            f"{selected_case} is not homogeneous. Solid-vacuum interface support is pending."
        )

    grid = make_grid(config["domain"])
    dataset_root = root / str(config["output"]["dataset_root"])
    material_config = config["material"]
    material = isotropic_material(
        float(material_config["rho_kg_m3"]),
        float(material_config["E_Pa"]),
        float(material_config["nu"]),
    )
    expected_maps = {
        "rho": material.rho,
        "E": material.youngs_modulus,
        "lambda": material.lambda_lame,
        "mu": material.mu,
        "cp": material.cp,
        "cs": material.cs,
    }
    _validate_stage1_case(
        dataset_root,
        selected_case,
        grid.shape,
        grid.x,
        grid.z,
        expected_maps,
    )
    solver_config = config["solver"]
    excitation_config = config["excitation"]
    output_config = config["output"]
    wavefields_root = root / str(output_config["wavefields_root"])
    animations_root = root / str(output_config["animations_root"])
    validation_root = root / str(output_config["validation_root"])
    figures_root = root / str(output_config["figures_root"])
    for path in (wavefields_root, animations_root, validation_root, dataset_root / "signals"):
        path.mkdir(parents=True, exist_ok=True)

    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter("always", RuntimeWarning)
        stability = assess_stability(
            grid=grid,
            cp_max=material.cp,
            cs_min=material.cs,
            frequency_hz=float(excitation_config["frequency_mhz"]) * 1e6,
            simulation_time_s=float(solver_config["simulation_time_us"]) * 1e-6,
            cfl_factor=float(solver_config["cfl_factor"]),
            bandwidth_factor=float(solver_config["bandwidth_factor"]),
            minimum_points_per_wavelength=float(solver_config["minimum_points_per_wavelength"]),
            preferred_points_per_wavelength=float(solver_config["preferred_points_per_wavelength"]),
        )
        result = run_fdtd(
            grid=grid,
            material=material,
            stability=stability,
            excitation_configuration=excitation_config,
            receiver_configuration=config["receivers"],
            boundary_configuration=config["boundaries"],
            dtype_name=str(solver_config["dtype"]),
            snapshot_interval=int(solver_config["snapshot_interval"]),
            energy_interval=int(solver_config["energy_interval"]),
            show_progress=bool(solver_config.get("show_progress", True)),
        )
    wavefield_path = wavefields_root / f"{selected_case}_wavefields.npz"
    np.savez_compressed(
        wavefield_path,
        vx_final=result.vx,
        vz_final=result.vz,
        sxx_final=result.sxx,
        szz_final=result.szz,
        sxz_final=result.sxz,
        snapshot_magnitude=result.snapshot_magnitude,
        snapshot_steps=result.snapshot_steps,
        snapshot_times_s=result.snapshot_times_s,
        x_cell_m=grid.x,
        z_cell_m=grid.z,
        x_node_m=np.arange(grid.x.size + 1, dtype=np.float64) * grid.dx,
        z_node_m=np.arange(grid.z.size + 1, dtype=np.float64) * grid.dz,
        dt_s=stability.dt,
    )

    signal_path = dataset_root / "signals" / f"{selected_case}_receivers.npz"
    configuration_yaml = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    np.savez_compressed(
        signal_path,
        time_s=result.receiver_times_s,
        receiver_positions_xz_m=np.column_stack((result.receiver_x_m, result.receiver_z_m)),
        vx_m_s=result.receiver_vx,
        vz_m_s=result.receiver_vz,
        signal_units=np.array("m/s"),
        position_units=np.array("m"),
        configuration_yaml=np.array(configuration_yaml),
    )

    energy_path = validation_root / f"{selected_case}_energy.csv"
    with energy_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time_s", "mechanical_energy_J_per_m"))
        writer.writerows(zip(result.energy_times_s, result.energy_j_per_m))

    config_snapshot = validation_root / f"{selected_case}_config_used.yaml"
    shutil.copyfile(config_path, config_snapshot)
    figures = plot_simulation_results(
        selected_case,
        result,
        grid,
        figures_root,
        animations_root,
        make_animation=bool(solver_config.get("generate_animation", False)),
    )

    arrival_diagnostics: dict[str, float] = {}
    if result.receiver_vz.shape[1] >= 2:
        try:
            first = first_threshold_arrival(result.receiver_vz[:, 0], result.receiver_times_s)
            second = first_threshold_arrival(result.receiver_vz[:, 1], result.receiver_times_s)
            separation = float(
                np.hypot(
                    result.receiver_x_m[1] - result.receiver_x_m[0],
                    result.receiver_z_m[1] - result.receiver_z_m[0],
                )
            )
            if second > first:
                arrival_diagnostics = {
                    "first_receiver_arrival_s": first,
                    "second_receiver_arrival_s": second,
                    "delay_s": second - first,
                    "receiver_separation_m": separation,
                    "estimated_onset_speed_m_s": separation / (second - first),
                }
        except ValueError:
            arrival_diagnostics = {}

    summary: dict[str, Any] = {
        "case": selected_case,
        "material": {
            "rho_kg_m3": material.rho,
            "E_Pa": material.youngs_modulus,
            "nu": material.poisson_ratio,
            "lambda_Pa": material.lambda_lame,
            "mu_Pa": material.mu,
            "cp_m_s": material.cp,
            "cs_m_s": material.cs,
        },
        "grid_shape_zyx": list(grid.shape),
        "dx_m": grid.dx,
        "dz_m": grid.dz,
        "dt_max_s": stability.dt_max,
        "dt_s": stability.dt,
        "cfl_factor": stability.dt / stability.dt_max,
        "nt": stability.nt,
        "simulated_time_s": stability.simulated_time,
        "central_frequency_hz": result.source.frequency_hz,
        "maximum_excitation_frequency_hz": stability.maximum_frequency,
        "shear_points_per_wavelength": stability.shear_points_per_wavelength,
        "longitudinal_points_per_wavelength": stability.longitudinal_points_per_wavelength,
        "boundary_mode": config["boundaries"]["mode"],
        "dtype": solver_config["dtype"],
        "runtime_s": result.runtime_s,
        "estimated_memory_bytes": result.estimated_memory_bytes,
        "arrival_diagnostic": arrival_diagnostics,
        "warnings": [str(item.message) for item in captured_warnings],
        "outputs": {
            "wavefields": wavefield_path.relative_to(root).as_posix(),
            "receivers": signal_path.relative_to(root).as_posix(),
            "energy": energy_path.relative_to(root).as_posix(),
            "config": config_snapshot.relative_to(root).as_posix(),
            "figures": [path.relative_to(root).as_posix() for path in figures],
        },
        "energy_units": "J per meter of out-of-plane thickness",
        "source_units": "Pa/s stress rate, applied as dt times the Ricker wavelet",
    }
    summary_path = validation_root / f"{selected_case}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"{selected_case}: dt={stability.dt:.6e} s, nt={stability.nt}, "
        f"runtime={result.runtime_s:.2f} s, estimated memory="
        f"{result.estimated_memory_bytes / (1024**2):.1f} MiB"
    )
    for message in summary["warnings"]:
        print(f"Resolution warning: {message}")
    return summary
