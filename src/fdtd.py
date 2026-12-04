"""Second-order velocity-stress elastic FDTD solver on a staggered grid."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray
from tqdm.auto import tqdm

from src.boundaries import boundary_factors, enforce_free_surface
from src.excitation import StressRateSource, make_stress_rate_source, ricker_wavelet
from src.geometry import Grid
from src.materials import IsotropicMaterial
from src.stability import StabilityResult


@dataclass(frozen=True)
class SimulationResult:
    """Fields, sparse snapshots, receiver traces, and energy from one run."""

    vx: NDArray[np.floating]
    vz: NDArray[np.floating]
    sxx: NDArray[np.floating]
    szz: NDArray[np.floating]
    sxz: NDArray[np.floating]
    snapshot_magnitude: NDArray[np.floating]
    snapshot_steps: NDArray[np.int64]
    snapshot_times_s: NDArray[np.float64]
    receiver_times_s: NDArray[np.float64]
    receiver_x_m: NDArray[np.float64]
    receiver_z_m: NDArray[np.float64]
    receiver_vx: NDArray[np.floating]
    receiver_vz: NDArray[np.floating]
    energy_times_s: NDArray[np.float64]
    energy_j_per_m: NDArray[np.float64]
    excitation_times_s: NDArray[np.float64]
    excitation_wavelet: NDArray[np.float64]
    source: StressRateSource
    runtime_s: float
    estimated_memory_bytes: int
    stability: StabilityResult


@dataclass(frozen=True)
class StaggeredCoefficients:
    """Material coefficients sampled at velocity/stress locations."""

    inverse_rho_vx: NDArray[np.floating]
    inverse_rho_vz: NDArray[np.floating]
    lambda_center: NDArray[np.floating]
    lambda_plus_2mu_center: NDArray[np.floating]
    mu_shear: NDArray[np.floating]


@dataclass
class FDTDWorkspace:
    """Reusable dynamic arrays; each acquisition explicitly resets these fields."""

    vx: NDArray[np.floating]
    vz: NDArray[np.floating]
    sxx: NDArray[np.floating]
    szz: NDArray[np.floating]
    sxz: NDArray[np.floating]


def make_fdtd_workspace(grid: Grid, dtype_name: str = "float32") -> FDTDWorkspace:
    """Allocate staggered fields once for repeated transmitter firings."""
    if dtype_name not in {"float32", "float64"}:
        raise ValueError("Solver dtype must be 'float32' or 'float64'.")
    dtype = np.dtype(dtype_name)
    nz, nx = grid.shape
    return FDTDWorkspace(
        vx=np.zeros((nz, nx + 1), dtype=dtype),
        vz=np.zeros((nz + 1, nx), dtype=dtype),
        sxx=np.zeros((nz, nx), dtype=dtype),
        szz=np.zeros((nz, nx), dtype=dtype),
        sxz=np.zeros((nz + 1, nx + 1), dtype=dtype),
    )


@njit(cache=True)
def _advance_velocity(
    vx: NDArray[np.floating],
    vz: NDArray[np.floating],
    sxx: NDArray[np.floating],
    szz: NDArray[np.floating],
    sxz: NDArray[np.floating],
    solid_mask: NDArray[np.bool_],
    inverse_rho_vx: NDArray[np.floating],
    inverse_rho_vz: NDArray[np.floating],
    damp_vx: NDArray[np.floating],
    damp_vz: NDArray[np.floating],
    dt: float,
    dx: float,
    dz: float,
    traction_free: bool,
) -> None:
    nz, nx = sxx.shape
    for j in range(nz):
        for i in range(nx + 1):
            if i == 0:
                multiplier = 2.0 if traction_free else 1.0
                normal_gradient = multiplier * sxx[j, 0] / dx if solid_mask[j, 0] else 0.0
            elif i == nx:
                multiplier = 2.0 if traction_free else 1.0
                normal_gradient = (
                    -multiplier * sxx[j, nx - 1] / dx if solid_mask[j, nx - 1] else 0.0
                )
            else:
                left_solid = solid_mask[j, i - 1]
                right_solid = solid_mask[j, i]
                if left_solid and right_solid:
                    normal_gradient = (sxx[j, i] - sxx[j, i - 1]) / dx
                elif left_solid:
                    normal_gradient = -2.0 * sxx[j, i - 1] / dx
                elif right_solid:
                    normal_gradient = 2.0 * sxx[j, i] / dx
                else:
                    normal_gradient = 0.0
            shear_gradient = (sxz[j + 1, i] - sxz[j, i]) / dz
            if inverse_rho_vx[j, i] == 0.0:
                vx[j, i] = 0.0
            else:
                vx[j, i] = (
                    vx[j, i]
                    + dt * (normal_gradient + shear_gradient) * inverse_rho_vx[j, i]
                ) * damp_vx[j, i]

    for j in range(nz + 1):
        for i in range(nx):
            if j == 0:
                multiplier = 2.0 if traction_free else 1.0
                normal_gradient = multiplier * szz[0, i] / dz if solid_mask[0, i] else 0.0
            elif j == nz:
                multiplier = 2.0 if traction_free else 1.0
                normal_gradient = (
                    -multiplier * szz[nz - 1, i] / dz if solid_mask[nz - 1, i] else 0.0
                )
            else:
                above_solid = solid_mask[j - 1, i]
                below_solid = solid_mask[j, i]
                if above_solid and below_solid:
                    normal_gradient = (szz[j, i] - szz[j - 1, i]) / dz
                elif above_solid:
                    normal_gradient = -2.0 * szz[j - 1, i] / dz
                elif below_solid:
                    normal_gradient = 2.0 * szz[j, i] / dz
                else:
                    normal_gradient = 0.0
            shear_gradient = (sxz[j, i + 1] - sxz[j, i]) / dx
            if inverse_rho_vz[j, i] == 0.0:
                vz[j, i] = 0.0
            else:
                vz[j, i] = (
                    vz[j, i]
                    + dt * (shear_gradient + normal_gradient) * inverse_rho_vz[j, i]
                ) * damp_vz[j, i]


@njit(cache=True)
def _advance_stress(
    vx: NDArray[np.floating],
    vz: NDArray[np.floating],
    sxx: NDArray[np.floating],
    szz: NDArray[np.floating],
    sxz: NDArray[np.floating],
    solid_mask: NDArray[np.bool_],
    lambda_center: NDArray[np.floating],
    lambda_plus_2mu_center: NDArray[np.floating],
    mu_shear: NDArray[np.floating],
    damp_normal: NDArray[np.floating],
    damp_shear: NDArray[np.floating],
    source_profile: NDArray[np.floating],
    source_rate: float,
    dt: float,
    dx: float,
    dz: float,
    traction_free: bool,
) -> None:
    nz, nx = sxx.shape
    for j in range(nz):
        for i in range(nx):
            if not solid_mask[j, i]:
                sxx[j, i] = 0.0
                szz[j, i] = 0.0
                continue
            dvx_dx = (vx[j, i + 1] - vx[j, i]) / dx
            dvz_dz = (vz[j + 1, i] - vz[j, i]) / dz
            sxx[j, i] = (
                sxx[j, i]
                + dt
                * (
                    lambda_plus_2mu_center[j, i] * dvx_dx
                    + lambda_center[j, i] * dvz_dz
                    + source_rate * source_profile[j, i]
                )
            ) * damp_normal[j, i]
            szz[j, i] = (
                szz[j, i]
                + dt
                * (
                    lambda_center[j, i] * dvx_dx
                    + lambda_plus_2mu_center[j, i] * dvz_dz
                    + source_rate * source_profile[j, i]
                )
            ) * damp_normal[j, i]

    for j in range(nz + 1):
        for i in range(nx + 1):
            if traction_free and (j == 0 or j == nz or i == 0 or i == nx):
                sxz[j, i] = 0.0
                continue
            if mu_shear[j, i] == 0.0:
                sxz[j, i] = 0.0
                continue
            if j == 0:
                dvx_dz = (-2.0 * vx[0, i] + 3.0 * vx[1, i] - vx[2, i]) / dz
            elif j == nz:
                dvx_dz = (2.0 * vx[nz - 1, i] - 3.0 * vx[nz - 2, i] + vx[nz - 3, i]) / dz
            else:
                dvx_dz = (vx[j, i] - vx[j - 1, i]) / dz
            if i == 0:
                dvz_dx = (-2.0 * vz[j, 0] + 3.0 * vz[j, 1] - vz[j, 2]) / dx
            elif i == nx:
                dvz_dx = (2.0 * vz[j, nx - 1] - 3.0 * vz[j, nx - 2] + vz[j, nx - 3]) / dx
            else:
                dvz_dx = (vz[j, i] - vz[j, i - 1]) / dx
            sxz[j, i] = (
                sxz[j, i] + dt * mu_shear[j, i] * (dvx_dz + dvz_dx)
            ) * damp_shear[j, i]


@njit(cache=True)
def _mechanical_energy(
    vx: NDArray[np.floating],
    vz: NDArray[np.floating],
    sxx: NDArray[np.floating],
    szz: NDArray[np.floating],
    sxz: NDArray[np.floating],
    solid_mask: NDArray[np.bool_],
    rho: float,
    lame_lambda: float,
    mu: float,
    cell_area: float,
) -> float:
    """Plane-strain mechanical energy integrated per unit out-of-plane thickness."""
    nz, nx = sxx.shape
    total = 0.0
    denominator = 4.0 * mu * (lame_lambda + mu)
    for j in range(nz):
        for i in range(nx):
            if not solid_mask[j, i]:
                continue
            vx_center = 0.5 * (vx[j, i] + vx[j, i + 1])
            vz_center = 0.5 * (vz[j, i] + vz[j + 1, i])
            kinetic = 0.5 * rho * (vx_center**2 + vz_center**2)
            shear_center = 0.25 * (
                sxz[j, i] + sxz[j, i + 1] + sxz[j + 1, i] + sxz[j + 1, i + 1]
            )
            strain_xx = (
                (lame_lambda + 2.0 * mu) * sxx[j, i] - lame_lambda * szz[j, i]
            ) / denominator
            strain_zz = (
                (lame_lambda + 2.0 * mu) * szz[j, i] - lame_lambda * sxx[j, i]
            ) / denominator
            elastic = 0.5 * (
                sxx[j, i] * strain_xx
                + szz[j, i] * strain_zz
                + shear_center**2 / mu
            )
            total += (kinetic + elastic) * cell_area
    return total


def interpolate_homogeneous_coefficients(
    grid: Grid,
    material: IsotropicMaterial,
    dtype: np.dtype,
    solid_mask: NDArray[np.bool_] | None = None,
) -> StaggeredCoefficients:
    """Sample solid constants onto staggered locations without void densities."""
    nz, nx = grid.shape
    if solid_mask is None:
        solid_mask = np.ones((nz, nx), dtype=np.bool_)
    if solid_mask.shape != (nz, nx):
        raise ValueError("Solid mask shape must match the configured grid.")

    inverse_rho_vx = np.zeros((nz, nx + 1), dtype=dtype)
    for i in range(nx + 1):
        left = max(i - 1, 0)
        right = min(i, nx - 1)
        adjacent_solid = solid_mask[:, left] | solid_mask[:, right]
        inverse_rho_vx[adjacent_solid, i] = 1.0 / material.rho
    inverse_rho_vz = np.zeros((nz + 1, nx), dtype=dtype)
    for j in range(nz + 1):
        above = max(j - 1, 0)
        below = min(j, nz - 1)
        adjacent_solid = solid_mask[above, :] | solid_mask[below, :]
        inverse_rho_vz[j, adjacent_solid] = 1.0 / material.rho

    lam = np.where(solid_mask, material.lambda_lame, 0.0).astype(dtype, copy=False)
    lam_plus_2mu = np.where(
        solid_mask, material.lambda_lame + 2.0 * material.mu, 0.0
    ).astype(dtype, copy=False)
    padded = np.pad(solid_mask, ((1, 1), (1, 1)), mode="edge")
    node_solid = (
        padded[:-1, :-1]
        & padded[1:, :-1]
        & padded[:-1, 1:]
        & padded[1:, 1:]
    )
    mu_shear = np.where(node_solid, material.mu, 0.0).astype(dtype, copy=False)
    return StaggeredCoefficients(
        inverse_rho_vx=inverse_rho_vx,
        inverse_rho_vz=inverse_rho_vz,
        lambda_center=lam,
        lambda_plus_2mu_center=lam_plus_2mu,
        mu_shear=mu_shear,
    )


def run_fdtd(
    grid: Grid,
    material: IsotropicMaterial,
    stability: StabilityResult,
    excitation_configuration: dict[str, Any],
    receiver_configuration: list[dict[str, float]],
    boundary_configuration: dict[str, Any],
    dtype_name: str = "float32",
    snapshot_interval: int = 50,
    energy_interval: int = 10,
    show_progress: bool = True,
    solid_mask: NDArray[np.bool_] | None = None,
    prepared_coefficients: StaggeredCoefficients | None = None,
    prepared_damping: dict[str, NDArray[np.floating]] | None = None,
    workspace: FDTDWorkspace | None = None,
    record_snapshots: bool = True,
    record_energy: bool = True,
    precomputed_source: StressRateSource | None = None,
    source_wavelet: NDArray[np.float64] | None = None,
) -> SimulationResult:
    """Run homogeneous or stair-stepped void FDTD with reusable coefficients/fields."""
    if dtype_name not in {"float32", "float64"}:
        raise ValueError("Solver dtype must be 'float32' or 'float64'.")
    if record_snapshots and snapshot_interval < 1:
        raise ValueError("Snapshot interval must be a positive integer.")
    if record_energy and energy_interval < 1:
        raise ValueError("Energy interval must be a positive integer.")
    if (
        stability.dt <= 0
        or stability.nt < 1
        or stability.dt > stability.dt_max * (1.0 + 1e-12)
    ):
        raise ValueError("Simulation time step does not satisfy the configured CFL limit.")
    if not receiver_configuration:
        raise ValueError("Configure at least one diagnostic receiver.")
    dtype = np.dtype(dtype_name)
    nz, nx = grid.shape
    if nz < 3 or nx < 3:
        raise ValueError("Second-order boundary stencils require at least three cells per axis.")
    if solid_mask is None:
        solid_mask = np.ones((nz, nx), dtype=np.bool_)
    else:
        solid_mask = np.asarray(solid_mask, dtype=np.bool_)
    if solid_mask.shape != (nz, nx) or not solid_mask.any():
        raise ValueError("Solid mask must match the grid and contain solid cells.")
    boundary_mode = str(boundary_configuration["mode"]).lower()
    if boundary_mode not in {"absorbing", "free"}:
        raise ValueError("Boundary mode must be 'absorbing' or 'free'.")
    coefficients = prepared_coefficients or interpolate_homogeneous_coefficients(
        grid, material, dtype, solid_mask
    )
    if coefficients.lambda_center.shape != (nz, nx):
        raise ValueError("Precomputed material coefficients do not match the grid.")
    source = precomputed_source or make_stress_rate_source(grid, excitation_configuration, dtype)
    if source.profile.shape != (nz, nx):
        raise ValueError("Precomputed source profile does not match the grid.")
    if stability.maximum_frequency < source.frequency_hz:
        raise ValueError("Stability assessment bandwidth is below the source central frequency.")
    source_profile = source.profile
    if not solid_mask.all():
        source_profile = np.where(solid_mask, source.profile, 0).astype(dtype, copy=False)
        if float(np.max(source_profile)) <= 0:
            raise ValueError("Source profile does not overlap any solid cells.")
        source_profile /= np.max(source_profile)
    damp = prepared_damping or boundary_factors(
        boundary_mode, grid, stability.dt, material.cp,
        int(boundary_configuration.get("sponge_cells", 30)),
        float(boundary_configuration.get("reflection_target", 1e-3)), dtype,
    )
    traction_free = boundary_mode == "free"

    workspace = workspace or make_fdtd_workspace(grid, dtype_name)
    expected_shapes = ((nz, nx + 1), (nz + 1, nx), (nz, nx), (nz, nx), (nz + 1, nx + 1))
    fields = (workspace.vx, workspace.vz, workspace.sxx, workspace.szz, workspace.sxz)
    if any(field.shape != shape or field.dtype != dtype for field, shape in zip(fields, expected_shapes)):
        raise ValueError("Reusable dynamic workspace has an incompatible shape or dtype.")
    for field in fields:
        field.fill(0)
    vx, vz, sxx, szz, sxz = fields
    source_steps = np.arange(1, stability.nt + 1, dtype=np.float64)
    excitation_times = source_steps * stability.dt
    if source_wavelet is None:
        wavelet = np.asarray(
            ricker_wavelet(excitation_times, source.frequency_hz, source.t0_s),
            dtype=np.float64,
        )
    else:
        wavelet = np.asarray(source_wavelet, dtype=np.float64)
        if wavelet.shape != (stability.nt,) or not np.isfinite(wavelet).all():
            raise ValueError("Precomputed source wavelet must be finite and match nt.")

    receiver_stencils: list[tuple[int, int, int, int, float, float]] = []
    receiver_x: list[float] = []
    receiver_z: list[float] = []
    for receiver in receiver_configuration:
        x_m = float(receiver["x_mm"]) * 1e-3
        z_m = float(receiver["z_mm"]) * 1e-3
        if not (0 <= x_m <= grid.width and 0 <= z_m <= grid.depth):
            raise ValueError("Receiver positions must lie inside the domain.")
        i0 = int(np.clip(np.searchsorted(grid.x, x_m, side="right") - 1, 0, nx - 2))
        j0 = int(np.clip(np.searchsorted(grid.z, z_m, side="right") - 1, 0, nz - 2))
        fx = float((x_m - grid.x[i0]) / (grid.x[i0 + 1] - grid.x[i0]))
        fz = float((z_m - grid.z[j0]) / (grid.z[j0 + 1] - grid.z[j0]))
        receiver_stencils.append((j0, j0 + 1, i0, i0 + 1, fz, fx))
        if not (
            solid_mask[j0, i0]
            and solid_mask[j0, i0 + 1]
            and solid_mask[j0 + 1, i0]
            and solid_mask[j0 + 1, i0 + 1]
        ):
            raise ValueError("Receiver interpolation stencil intersects a void cell.")
        receiver_x.append(x_m)
        receiver_z.append(z_m)
    receiver_vx = np.zeros((stability.nt, len(receiver_stencils)), dtype=dtype)
    receiver_vz = np.zeros_like(receiver_vx)

    if record_snapshots:
        snapshot_steps = list(range(snapshot_interval, stability.nt + 1, snapshot_interval))
        if not snapshot_steps or snapshot_steps[-1] != stability.nt:
            snapshot_steps.append(stability.nt)
        snapshot_data = np.empty((len(snapshot_steps), nz, nx), dtype=dtype)
    else:
        snapshot_steps = []
        snapshot_data = np.empty((0, nz, nx), dtype=dtype)
    snapshot_times = np.asarray(snapshot_steps, dtype=np.float64) * stability.dt
    energy_steps = [0] if record_energy else []
    energy_values = [0.0] if record_energy else []
    next_snapshot = 0
    progress = tqdm(
        range(stability.nt),
        total=stability.nt,
        desc="FDTD",
        unit="step",
        disable=not show_progress,
    )
    start = perf_counter()
    for step in progress:
        _advance_velocity(
            vx,
            vz,
            sxx,
            szz,
            sxz,
            solid_mask,
            coefficients.inverse_rho_vx,
            coefficients.inverse_rho_vz,
            damp["vx"],
            damp["vz"],
            stability.dt,
            grid.dx,
            grid.dz,
            traction_free,
        )
        _advance_stress(
            vx,
            vz,
            sxx,
            szz,
            sxz,
            solid_mask,
            coefficients.lambda_center,
            coefficients.lambda_plus_2mu_center,
            coefficients.mu_shear,
            damp["normal"],
            damp["shear"],
            source_profile,
            source.amplitude_pa_per_s * wavelet[step],
            stability.dt,
            grid.dx,
            grid.dz,
            traction_free,
        )
        if traction_free:
            enforce_free_surface(sxz)

        for receiver_index, (j0, j1, i0, i1, fz, fx) in enumerate(receiver_stencils):
            vx00 = 0.5 * (vx[j0, i0] + vx[j0, i0 + 1])
            vx01 = 0.5 * (vx[j0, i1] + vx[j0, i1 + 1])
            vx10 = 0.5 * (vx[j1, i0] + vx[j1, i0 + 1])
            vx11 = 0.5 * (vx[j1, i1] + vx[j1, i1 + 1])
            vz00 = 0.5 * (vz[j0, i0] + vz[j0 + 1, i0])
            vz01 = 0.5 * (vz[j0, i1] + vz[j0 + 1, i1])
            vz10 = 0.5 * (vz[j1, i0] + vz[j1 + 1, i0])
            vz11 = 0.5 * (vz[j1, i1] + vz[j1 + 1, i1])
            receiver_vx[step, receiver_index] = (
                (1 - fz) * ((1 - fx) * vx00 + fx * vx01)
                + fz * ((1 - fx) * vx10 + fx * vx11)
            )
            receiver_vz[step, receiver_index] = (
                (1 - fz) * ((1 - fx) * vz00 + fx * vz01)
                + fz * ((1 - fx) * vz10 + fx * vz11)
            )

        completed_step = step + 1
        if record_snapshots and completed_step == snapshot_steps[next_snapshot]:
            vx_center = 0.5 * (vx[:, :-1] + vx[:, 1:])
            vz_center = 0.5 * (vz[:-1, :] + vz[1:, :])
            snapshot_data[next_snapshot] = np.sqrt(vx_center**2 + vz_center**2)
            next_snapshot += 1
        if record_energy and (
            completed_step % energy_interval == 0 or completed_step == stability.nt
        ):
            energy = _mechanical_energy(
                vx,
                vz,
                sxx,
                szz,
                sxz,
                solid_mask,
                material.rho,
                material.lambda_lame,
                material.mu,
                grid.dx * grid.dz,
            )
            energy_steps.append(completed_step)
            energy_values.append(energy)

    runtime_s = perf_counter() - start
    dynamic_arrays = (vx, vz, sxx, szz, sxz)
    auxiliary_arrays = (
        coefficients.inverse_rho_vx,
        coefficients.inverse_rho_vz,
        coefficients.lambda_center,
        coefficients.lambda_plus_2mu_center,
        coefficients.mu_shear,
        *damp.values(),
        source.profile,
        receiver_vx,
        receiver_vz,
        snapshot_data,
    )
    estimated_memory_bytes = sum(array.nbytes for array in dynamic_arrays + auxiliary_arrays)
    energy_times = np.asarray(energy_steps, dtype=np.float64) * stability.dt
    return SimulationResult(
        vx=vx,
        vz=vz,
        sxx=sxx,
        szz=szz,
        sxz=sxz,
        snapshot_magnitude=snapshot_data,
        snapshot_steps=np.asarray(snapshot_steps, dtype=np.int64),
        snapshot_times_s=snapshot_times,
        receiver_times_s=(np.arange(stability.nt, dtype=np.float64) + 0.5) * stability.dt,
        receiver_x_m=np.asarray(receiver_x, dtype=np.float64),
        receiver_z_m=np.asarray(receiver_z, dtype=np.float64),
        receiver_vx=receiver_vx,
        receiver_vz=receiver_vz,
        energy_times_s=energy_times,
        energy_j_per_m=np.asarray(energy_values, dtype=np.float64),
        excitation_times_s=excitation_times,
        excitation_wavelet=wavelet,
        source=source,
        runtime_s=runtime_s,
        estimated_memory_bytes=estimated_memory_bytes,
        stability=stability,
    )


def first_threshold_arrival(
    signal: NDArray[np.floating], times_s: NDArray[np.float64], fraction: float = 0.05
) -> float:
    """Estimate a first-break time from a fixed fraction of that trace's peak.

    This is an onset estimate, not the time of the signal maximum. A quantitative
    travel-time/dispersion study is deferred to the convergence stage.
    """
    if not 0 < fraction < 1 or signal.size != times_s.size:
        raise ValueError("Arrival threshold and signal/time vector are inconsistent.")
    peak = float(np.max(np.abs(signal)))
    if peak == 0:
        raise ValueError("Cannot estimate an arrival from a zero signal.")
    indices = np.flatnonzero(np.abs(signal) >= fraction * peak)
    if indices.size == 0:
        raise ValueError("No signal samples crossed the arrival threshold.")
    return float(times_s[indices[0]])


