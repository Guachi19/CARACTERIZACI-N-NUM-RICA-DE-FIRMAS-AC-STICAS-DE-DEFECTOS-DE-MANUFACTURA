"""Numerical/physical validation and two-grid sensitivity checks."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.boundaries import enforce_free_surface
from src.dataset import load_config
from src.fdtd import (
    first_threshold_arrival,
    interpolate_homogeneous_coefficients,
    run_fdtd,
)
from src.geometry import make_grid
from src.materials import isotropic_material
from src.stability import assess_stability


def _run_reduced_case(
    width_mm: float,
    depth_mm: float,
    spacing_mm: float,
    frequency_mhz: float,
    duration_us: float,
    boundary_mode: str = "absorbing",
    solid_mask: np.ndarray | None = None,
    source_x_mm: float = 6.0,
    source_z_mm: float = 1.2,
    receiver_positions: tuple[tuple[float, float], ...] = ((6.0, 4.2), (6.0, 8.2)),
) -> tuple[Any, Any, Any]:
    domain = {
        "width_mm": width_mm,
        "depth_mm": depth_mm,
        "dx_mm": spacing_mm,
        "dz_mm": spacing_mm,
    }
    grid = make_grid(domain)
    material = isotropic_material(2700.0, 69e9, 0.33)
    stability = assess_stability(
        grid,
        material.cp,
        material.cs,
        frequency_mhz * 1e6,
        duration_us * 1e-6,
        0.7,
        bandwidth_factor=2,
        minimum_points_per_wavelength=6,
        preferred_points_per_wavelength=10,
    )
    excitation = {
        "type": "isotropic_stress_rate",
        "frequency_mhz": frequency_mhz,
        "amplitude_pa_per_s": 1e12,
        "sigma_mm": 0.5,
        "x_mm": source_x_mm,
        "z_mm": source_z_mm,
        "t0_cycles": 1.5,
    }
    receivers = [{"x_mm": x, "z_mm": z} for x, z in receiver_positions]
    boundary = {
        "mode": boundary_mode,
        "sponge_cells": max(1, round(2.0 / spacing_mm)),
        "reflection_target": 1e-3,
    }
    coefficients = interpolate_homogeneous_coefficients(
        grid, material, np.dtype("float64"), solid_mask
    )
    result = run_fdtd(
        grid,
        material,
        stability,
        excitation,
        receivers,
        boundary,
        dtype_name="float64",
        show_progress=False,
        solid_mask=solid_mask,
        prepared_coefficients=coefficients,
        record_snapshots=False,
        record_energy=False,
    )
    return grid, material, result


def _arrival_velocity(result: Any, theoretical_speed: float) -> dict[str, float]:
    first = first_threshold_arrival(result.receiver_vz[:, 0], result.receiver_times_s)
    second = first_threshold_arrival(result.receiver_vz[:, 1], result.receiver_times_s)
    distance = float(
        np.hypot(
            result.receiver_x_m[1] - result.receiver_x_m[0],
            result.receiver_z_m[1] - result.receiver_z_m[0],
        )
    )
    delay = second - first
    if delay <= 0 or distance <= 0:
        raise RuntimeError("Receiver first-break times are not ordered or positions coincide.")
    numerical_speed = distance / delay
    relative_error = abs(numerical_speed - theoretical_speed) / theoretical_speed * 100.0
    return {
        "arrival_1_s": first,
        "arrival_2_s": second,
        "distance_m": distance,
        "delay_s": delay,
        "numerical_cp_m_s": numerical_speed,
        "theoretical_cp_m_s": theoretical_speed,
        "relative_error_percent": relative_error,
    }


def run_stage3(config_path: Path) -> dict[str, Any]:
    """Run D00 checks, a planar void-interface reflection test, and mesh sensitivity."""
    config_path = config_path.resolve()
    root = config_path.parent
    config = load_config(config_path)
    grid = make_grid(config["domain"])
    material_config = config["material"]
    material = isotropic_material(
        float(material_config["rho_kg_m3"]),
        float(material_config["E_Pa"]),
        float(material_config["nu"]),
    )
    dataset_root = root / str(config["output"]["dataset_root"])
    with np.load(dataset_root / "ground_truth" / "D00_mask.npz") as ground_truth:
        mask = ground_truth["ground_truth"]
    with np.load(dataset_root / "material_maps" / "D00_maps.npz") as maps:
        solid_maps_finite = all(
            np.isfinite(maps[name]).all() and np.all(maps[name] > 0)
            for name in ("rho", "E", "lambda", "mu", "cp", "cs")
        )
    if mask.shape != grid.shape or np.any(mask) or not solid_maps_finite:
        raise ValueError("D00 stage-1 mask or material maps are invalid for validation.")

    solver_config = config["solver"]
    excitation = config["excitation"]
    stability = assess_stability(
        grid,
        material.cp,
        material.cs,
        float(excitation["frequency_mhz"]) * 1e6,
        float(solver_config["simulation_time_us"]) * 1e-6,
        float(solver_config["cfl_factor"]),
        float(solver_config["bandwidth_factor"]),
        float(solver_config["minimum_points_per_wavelength"]),
        float(solver_config["preferred_points_per_wavelength"]),
    )
    reference = run_fdtd(
        grid,
        material,
        stability,
        excitation,
        config["receivers"],
        config["boundaries"],
        dtype_name="float64",
        show_progress=bool(solver_config.get("show_progress", True)),
        record_snapshots=False,
        record_energy=False,
    )
    finite_fields = all(
        np.isfinite(field).all()
        for field in (reference.vx, reference.vz, reference.sxx, reference.szz, reference.sxz)
    )
    if not finite_fields:
        raise RuntimeError("D00 produced non-finite dynamic fields.")
    arrival = _arrival_velocity(reference, material.cp)
    if arrival["relative_error_percent"] > 5.0:
        raise RuntimeError(
            "Longitudinal speed error exceeds 5%; investigate sampling, source bandwidth, "
            "and grid dispersion before starting FMC."
        )

    sensitivities: list[dict[str, float]] = []
    for spacing in (0.2, 0.1):
        _, _, result = _run_reduced_case(
            width_mm=12.0,
            depth_mm=12.0,
            spacing_mm=spacing,
            frequency_mhz=0.5,
            duration_us=8.0,
        )
        sensitivities.append(
            {"spacing_mm": spacing, **_arrival_velocity(result, material.cp)}
        )
    mesh_difference_percent = (
        abs(sensitivities[0]["numerical_cp_m_s"] - sensitivities[1]["numerical_cp_m_s"])
        / sensitivities[1]["numerical_cp_m_s"]
        * 100.0
    )

    interface_grid = make_grid(
        {"width_mm": 20.0, "depth_mm": 20.0, "dx_mm": 0.2, "dz_mm": 0.2}
    )
    interface_mask = np.ones(interface_grid.shape, dtype=np.bool_)
    interface_mask[:, 50:] = False
    interface_stability = assess_stability(
        interface_grid, material.cp, material.cs, 0.5e6, 8e-6, 0.7, 2, 6, 10
    )
    interface_excitation = {
        "type": "isotropic_stress_rate",
        "frequency_mhz": 0.5,
        "amplitude_pa_per_s": 1e12,
        "sigma_mm": 0.5,
        "x_mm": 5.0,
        "z_mm": 10.0,
        "t0_cycles": 1.5,
    }
    interface_receiver = [{"x_mm": 8.0, "z_mm": 10.0}]
    interface_boundary = {"mode": "absorbing", "sponge_cells": 6, "reflection_target": 1e-3}
    interface_coefficients = interpolate_homogeneous_coefficients(
        interface_grid, material, np.dtype("float64"), interface_mask
    )
    void_result = run_fdtd(
        interface_grid,
        material,
        interface_stability,
        interface_excitation,
        interface_receiver,
        interface_boundary,
        dtype_name="float64",
        show_progress=False,
        solid_mask=interface_mask,
        prepared_coefficients=interface_coefficients,
        record_snapshots=False,
        record_energy=False,
    )
    control_result = run_fdtd(
        interface_grid,
        material,
        interface_stability,
        interface_excitation,
        interface_receiver,
        interface_boundary,
        dtype_name="float64",
        show_progress=False,
        record_snapshots=False,
        record_energy=False,
    )
    early = (void_result.receiver_times_s >= 0) & (void_result.receiver_times_s < 2e-6)
    reflected = (void_result.receiver_times_s >= 4.5e-6) & (
        void_result.receiver_times_s < 7.5e-6
    )
    early_delta = float(
        np.max(
            np.abs(
                void_result.receiver_vx[early, 0] - control_result.receiver_vx[early, 0]
            )
        )
    )
    reflected_delta = float(
        np.max(
            np.abs(
                void_result.receiver_vx[reflected, 0]
                - control_result.receiver_vx[reflected, 0]
            )
        )
    )
    reflection_ratio = reflected_delta / max(early_delta, np.finfo(float).tiny)
    void_stresses_zero = (
        np.count_nonzero(void_result.sxx[:, 50:]) == 0
        and np.count_nonzero(void_result.szz[:, 50:]) == 0
        and np.count_nonzero(void_result.vz[:, 50:]) == 0
    )
    if reflection_ratio < 100.0 or not void_stresses_zero:
        raise RuntimeError("Planar solid-vacuum interface reflection test did not pass.")

    free_grid, _, free_result = _run_reduced_case(
        width_mm=12.0,
        depth_mm=12.0,
        spacing_mm=0.2,
        frequency_mhz=0.5,
        duration_us=2.0,
        boundary_mode="free",
    )
    free_traction_pass = bool(
        np.all(free_result.sxz[0] == 0)
        and np.all(free_result.sxz[-1] == 0)
        and np.all(free_result.sxz[:, 0] == 0)
        and np.all(free_result.sxz[:, -1] == 0)
    )
    if not free_traction_pass:
        raise RuntimeError("Outer free-traction boundary check failed.")

    validation: dict[str, Any] = {
        "case": "D00",
        "theoretical": {
            "cp_m_s": material.cp,
            "cs_m_s": material.cs,
            "rho_kg_m3": material.rho,
            "lambda_Pa": material.lambda_lame,
            "mu_Pa": material.mu,
        },
        "numerical_longitudinal": {
            **arrival,
            "method": "first crossing of 5% of each receiver's own peak in vz",
        },
        "cfl": {
            "stable": stability.dt <= stability.dt_max,
            "dt_max_s": stability.dt_max,
            "dt_s": stability.dt,
            "cfl_factor": stability.dt / stability.dt_max,
            "nt": stability.nt,
            "finite_fields": finite_fields,
        },
        "resolution_sensitivity": {
            "runs": sensitivities,
            "relative_speed_difference_percent": mesh_difference_percent,
            "formal_convergence_claim": False,
        },
        "planar_void_interface": {
            "passed": reflection_ratio >= 100.0 and void_stresses_zero,
            "geometry": "vertical solid-vacuum half-space interface, staircase aligned to cells",
            "early_control_difference_m_s": early_delta,
            "reflected_window_difference_m_s": reflected_delta,
            "difference_ratio": reflection_ratio,
            "void_normal_stresses_remain_zero": void_stresses_zero,
        },
        "free_boundary": {
            "passed": free_traction_pass,
            "shear_traction_zero_on_external_edges": free_traction_pass,
        },
        "units": {
            "length": "m internally",
            "time": "s internally",
            "stress": "Pa",
            "velocity": "m/s",
        },
        "limitations": [
            "Only two spatial resolutions were compared; this is sensitivity, not formal convergence.",
            "The 5% per-trace threshold is a first-break estimate, not a full dispersion analysis.",
            "Void interfaces are stair-stepped at cell centers; subcell geometry is unresolved.",
        ],
    }
    validation_root = root / str(config["output"]["validation_root"])
    figures_root = root / str(config["output"]["figures_root"])
    validation_root.mkdir(parents=True, exist_ok=True)
    figures_root.mkdir(parents=True, exist_ok=True)
    (validation_root / "validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    rows = [
        ("theoretical_cp", material.cp, "m/s", True, "Isotropic plane-strain material"),
        ("theoretical_cs", material.cs, "m/s", True, "Isotropic plane-strain material"),
        (
            "numerical_cp",
            arrival["numerical_cp_m_s"],
            "m/s",
            arrival["relative_error_percent"] <= 5,
            "5% first-break threshold, two receivers",
        ),
        (
            "relative_cp_error",
            arrival["relative_error_percent"],
            "%",
            arrival["relative_error_percent"] <= 5,
            "Must be <= 5% before FMC",
        ),
        ("cfl_dt", stability.dt, "s", stability.dt <= stability.dt_max, "CFL checked"),
        ("finite_fields", int(finite_fields), "boolean", finite_fields, "D00 float64 reference"),
        (
            "void_interface_reflection_ratio",
            reflection_ratio,
            "dimensionless",
            reflection_ratio >= 100,
            "Late reflected-window versus early-window difference",
        ),
        (
            "resolution_speed_difference",
            mesh_difference_percent,
            "%",
            True,
            "Two-grid sensitivity only; not convergence proof",
        ),
        ("free_boundary_traction", int(free_traction_pass), "boolean", free_traction_pass, "sxz outer edges"),
    ]
    with (validation_root / "validation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("check", "value", "units", "passed", "method"))
        writer.writerows(rows)

    fig, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    time_us = reference.receiver_times_s * 1e6
    for index in range(reference.receiver_vz.shape[1]):
        axis.plot(
            time_us,
            reference.receiver_vz[:, index],
            label=f"R{index + 1} z={reference.receiver_z_m[index] * 1e3:.2f} mm",
        )
        arrival_time = arrival["arrival_1_s"] if index == 0 else arrival["arrival_2_s"]
        axis.axvline(arrival_time * 1e6, color=f"C{index}", linestyle="--", alpha=0.7)
    axis.set(
        title=(
            f"Longitudinal first-break validation: "
            f"c_num={arrival['numerical_cp_m_s']:.1f} m/s, "
            f"error={arrival['relative_error_percent']:.3f}%"
        ),
        xlabel="Time (µs)",
        ylabel="vz (m/s)",
    )
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.savefig(figures_root / "velocity_validation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return validation
