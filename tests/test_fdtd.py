from dataclasses import replace

import numpy as np
import pytest

from src.fdtd import (
    first_threshold_arrival,
    interpolate_homogeneous_coefficients,
    make_fdtd_workspace,
    run_fdtd,
)
from src.geometry import make_grid
from src.materials import isotropic_material
from src.stability import assess_stability


def setup_case(simulation_time_s=8e-6):
    grid = make_grid({"width_mm": 20, "depth_mm": 20, "dx_mm": 0.2, "dz_mm": 0.2})
    material = isotropic_material(2700, 69e9, 0.33)
    stability = assess_stability(
        grid, material.cp, material.cs, 0.5e6, simulation_time_s, 0.7,
        bandwidth_factor=2, minimum_points_per_wavelength=6,
        preferred_points_per_wavelength=8,
    )
    excitation = {
        "type": "isotropic_stress_rate",
        "frequency_mhz": 0.5,
        "amplitude_pa_per_s": 1e12,
        "sigma_mm": 0.5,
        "x_mm": 10.0,
        "z_mm": 2.0,
        "t0_cycles": 1.5,
    }
    receivers = [{"x_mm": 10.0, "z_mm": 8.0}, {"x_mm": 10.0, "z_mm": 12.0}]
    boundaries = {"mode": "absorbing", "sponge_cells": 8, "reflection_target": 1e-3}
    return grid, material, stability, excitation, receivers, boundaries


def run_case(amplitude=1e12, simulation_time_s=8e-6):
    grid, material, stability, excitation, receivers, boundaries = setup_case(simulation_time_s)
    excitation["amplitude_pa_per_s"] = amplitude
    result = run_fdtd(
        grid, material, stability, excitation, receivers, boundaries,
        dtype_name="float64", snapshot_interval=25, energy_interval=5, show_progress=False,
    )
    return grid, material, stability, result


def test_staggered_dimensions_finite_fields_and_repeatability() -> None:
    grid, _, stability, result = run_case()
    _, _, _, repeated = run_case()
    nz, nx = grid.shape
    assert result.sxx.shape == result.szz.shape == (nz, nx)
    assert result.vx.shape == (nz, nx + 1)
    assert result.vz.shape == (nz + 1, nx)
    assert result.sxz.shape == (nz + 1, nx + 1)
    assert result.snapshot_magnitude.shape[1:] == (nz, nx)
    assert result.receiver_vx.shape == (stability.nt, 2)
    for field in (result.vx, result.vz, result.sxx, result.szz, result.sxz):
        assert np.isfinite(field).all()
    assert np.array_equal(result.vx, repeated.vx)
    assert np.array_equal(result.vz, repeated.vz)
    assert np.array_equal(result.sxx, repeated.sxx)


def test_zero_source_preserves_zero_state() -> None:
    _, _, _, result = run_case(amplitude=0.0, simulation_time_s=2e-6)
    for field in (result.vx, result.vz, result.sxx, result.szz, result.sxz):
        assert np.count_nonzero(field) == 0
    assert np.count_nonzero(result.receiver_vx) == 0
    assert np.count_nonzero(result.receiver_vz) == 0
    assert np.all(result.energy_j_per_m == 0)


def test_free_boundary_enforcement_does_not_zero_normal_stress() -> None:
    grid, material, stability, excitation, receivers, _ = setup_case(2e-6)
    result = run_fdtd(
        grid,
        material,
        stability,
        excitation,
        receivers,
        {"mode": "free"},
        dtype_name="float64",
        snapshot_interval=20,
        energy_interval=10,
        show_progress=False,
    )
    assert np.all(result.sxz[0, :] == 0)
    assert np.all(result.sxz[-1, :] == 0)
    assert np.all(result.sxz[:, 0] == 0)
    assert np.all(result.sxz[:, -1] == 0)
    assert np.any(result.sxx != 0)
    assert np.any(result.szz != 0)


def test_longitudinal_first_break_between_receivers_is_consistent_with_cp() -> None:
    _, material, _, result = run_case(simulation_time_s=8e-6)
    first = first_threshold_arrival(result.receiver_vz[:, 0], result.receiver_times_s)
    second = first_threshold_arrival(result.receiver_vz[:, 1], result.receiver_times_s)
    separation = result.receiver_z_m[1] - result.receiver_z_m[0]
    measured_speed = separation / (second - first)
    assert second > first
    assert abs(measured_speed - material.cp) / material.cp < 0.35


def test_absorbing_boundary_reduces_late_energy() -> None:
    _, _, _, result = run_case(simulation_time_s=20e-6)
    assert np.isfinite(result.energy_j_per_m).all()
    assert np.all(result.energy_j_per_m >= 0)
    assert result.energy_j_per_m[-1] < np.max(result.energy_j_per_m[4:])
    assert result.estimated_memory_bytes > 0


def test_arrival_estimator_rejects_zero_trace() -> None:
    with pytest.raises(ValueError, match="zero signal"):
        first_threshold_arrival(np.zeros(4), np.arange(4, dtype=np.float64))


def test_solver_rejects_a_time_step_above_the_cfl_limit() -> None:
    grid, material, stability, excitation, receivers, boundaries = setup_case(2e-6)
    unstable = replace(stability, dt=stability.dt_max * 1.01)
    with pytest.raises(ValueError, match="CFL"):
        run_fdtd(
            grid, material, unstable, excitation, receivers, boundaries,
            dtype_name="float64", show_progress=False,
        )


def test_solid_void_mask_blocks_void_fields_and_reflects_planar_p_wave() -> None:
    grid, material, stability, excitation, receivers, boundaries = setup_case(8e-6)
    excitation.update({"x_mm": 5.0, "z_mm": 10.0})
    receivers = [{"x_mm": 8.0, "z_mm": 10.0}]
    mask = np.ones(grid.shape, dtype=np.bool_)
    mask[:, 50:] = False
    coefficients = interpolate_homogeneous_coefficients(
        grid, material, np.dtype("float64"), mask
    )
    assert coefficients.inverse_rho_vx[20, 50] > 0
    assert coefficients.inverse_rho_vx[20, 51] == 0
    assert coefficients.inverse_rho_vz[20, 51] == 0
    assert coefficients.mu_shear[20, 51] == 0

    solid_result = run_fdtd(
        grid, material, stability, excitation, receivers, boundaries,
        dtype_name="float64", show_progress=False, solid_mask=mask,
        prepared_coefficients=coefficients, record_snapshots=False, record_energy=False,
    )
    control_coefficients = interpolate_homogeneous_coefficients(
        grid, material, np.dtype("float64")
    )
    control = run_fdtd(
        grid, material, stability, excitation, receivers, boundaries,
        dtype_name="float64", show_progress=False,
        prepared_coefficients=control_coefficients, record_snapshots=False, record_energy=False,
    )
    assert np.isfinite(solid_result.vx).all()
    assert np.count_nonzero(solid_result.sxx[:, 50:]) == 0
    assert np.count_nonzero(solid_result.szz[:, 50:]) == 0
    assert np.count_nonzero(solid_result.vx[:, 51:]) == 0
    assert np.count_nonzero(solid_result.vz[:, 50:]) == 0
    assert np.count_nonzero(solid_result.sxz[:, 51:]) == 0
    early = (solid_result.receiver_times_s >= 0.0) & (solid_result.receiver_times_s < 2e-6)
    reflected = (solid_result.receiver_times_s >= 4.5e-6) & (
        solid_result.receiver_times_s < 7.5e-6
    )
    early_difference = np.max(
        np.abs(solid_result.receiver_vx[early, 0] - control.receiver_vx[early, 0])
    )
    reflected_difference = np.max(
        np.abs(solid_result.receiver_vx[reflected, 0] - control.receiver_vx[reflected, 0])
    )
    assert reflected_difference > 100 * early_difference + 1e-8


def test_workspace_is_reset_and_snapshots_can_be_disabled() -> None:
    grid, material, stability, excitation, receivers, boundaries = setup_case(2e-6)
    workspace = make_fdtd_workspace(grid, "float64")
    first = run_fdtd(
        grid, material, stability, excitation, receivers, boundaries,
        dtype_name="float64", show_progress=False, workspace=workspace,
        record_snapshots=False, record_energy=False,
    )
    assert first.snapshot_magnitude.shape == (0, *grid.shape)
    excitation["amplitude_pa_per_s"] = 0.0
    second = run_fdtd(
        grid, material, stability, excitation, receivers, boundaries,
        dtype_name="float64", show_progress=False, workspace=workspace,
        record_snapshots=False, record_energy=False,
    )
    assert np.count_nonzero(second.vx) == 0
    assert np.count_nonzero(second.vz) == 0
    assert second.energy_j_per_m.size == 0


def test_float32_matches_float64_on_a_small_reference_case() -> None:
    grid, material, stability, excitation, receivers, boundaries = setup_case(4e-6)
    results = [
        run_fdtd(
            grid, material, stability, excitation, receivers, boundaries,
            dtype_name=dtype, show_progress=False, record_snapshots=False, record_energy=False,
        )
        for dtype in ("float32", "float64")
    ]
    reference = results[1].receiver_vz
    relative_error = np.linalg.norm(results[0].receiver_vz - reference) / np.linalg.norm(reference)
    assert relative_error < 1e-4
