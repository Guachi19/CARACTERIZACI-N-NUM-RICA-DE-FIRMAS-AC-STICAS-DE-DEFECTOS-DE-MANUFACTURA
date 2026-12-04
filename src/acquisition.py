"""Linear-array acquisition, resumable FMC collection, and signal features."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import ListedColormap
from numpy.typing import NDArray
from tqdm.auto import tqdm

from src.boundaries import boundary_factors
from src.dataset import load_config
from src.excitation import StressRateSource, make_stress_rate_source, ricker_wavelet
from src.fdtd import (
    FDTDWorkspace,
    interpolate_homogeneous_coefficients,
    make_fdtd_workspace,
    run_fdtd,
)
from src.geometry import Grid, make_grid
from src.materials import isotropic_material
from src.stability import StabilityResult, assess_stability
from src.transducers import (
    LinearArray,
    generate_linear_array,
    source_for_transducer,
    validate_positions_in_solid,
)
from src.validation import run_stage3
from src.visualization import plot_geometry_comparison


def _read_stage1_case(
    dataset_root: Path, case: str, grid: Grid
) -> tuple[NDArray[np.bool_], dict[str, NDArray]]:
    with np.load(dataset_root / "ground_truth" / f"{case}_mask.npz") as archive:
        mask_u8 = archive["ground_truth"]
        if not np.array_equal(archive["x_m"], grid.x) or not np.array_equal(archive["z_m"], grid.z):
            raise ValueError(f"{case} ground-truth coordinates do not match the grid.")
    if mask_u8.shape != grid.shape or not np.isin(mask_u8, (0, 1)).all():
        raise ValueError(f"{case} ground-truth mask is invalid.")
    mask = mask_u8.astype(np.bool_)
    maps: dict[str, NDArray] = {}
    with np.load(dataset_root / "material_maps" / f"{case}_maps.npz") as archive:
        for field in ("rho", "E", "lambda", "mu", "cp", "cs"):
            values = archive[field]
            if values.shape != grid.shape:
                raise ValueError(f"{case} property map {field} has an invalid shape.")
            if not np.isfinite(values[~mask]).all() or np.any(values[~mask] <= 0):
                raise ValueError(f"{case} solid cells contain invalid {field} values.")
            if mask.any() and not np.isnan(values[mask]).all():
                raise ValueError(f"{case} void cells must be NaN in the {field} map.")
            maps[field] = values
        if not np.array_equal(archive["x_m"], grid.x) or not np.array_equal(archive["z_m"], grid.z):
            raise ValueError(f"{case} map coordinates do not match the grid.")
    return mask, maps


def _array_for_count(config: dict[str, Any], count: int) -> LinearArray:
    transducer_config = {**config["transducers"], "count": count}
    return generate_linear_array(transducer_config, config["domain"])


def plot_transducer_layout(
    config: dict[str, Any],
    grid: Grid,
    case_masks: dict[str, NDArray[np.bool_]],
    array: LinearArray,
    output_path: Path,
) -> None:
    """Create one publication-scale layout figure for all specimen geometries."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    cmap = ListedColormap(["#e8eef4", "#a61c35"])
    extent = (0, grid.width * 1e3, grid.depth * 1e3, 0)
    image = None
    for axis, (case, mask) in zip(axes.flat, case_masks.items()):
        image = axis.imshow(
            mask.astype(np.uint8),
            origin="upper",
            extent=extent,
            cmap=cmap,
            interpolation="nearest",
            vmin=0,
            vmax=1,
        )
        axis.scatter(
            array.positions_mm[:, 0],
            array.positions_mm[:, 1],
            marker="v",
            s=35,
            color="#075b9a",
            edgecolors="white",
            linewidths=0.5,
            label="Transducer",
            zorder=3,
        )
        for index, (x_mm, z_mm) in enumerate(array.positions_mm):
            axis.annotate(
                f"T{index + 1}",
                (x_mm, z_mm),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color="#073b63",
            )
        axis.set(title=case, xlabel="x (mm)", ylabel="z (mm)")
        axis.set_xlim(0, grid.width * 1e3)
        axis.set_ylim(grid.depth * 1e3, 0)
        axis.set_aspect("equal")
        axis.legend(loc="lower right", fontsize=8)
    if image is not None:
        fig.colorbar(
            image,
            ax=axes.ravel().tolist(),
            ticks=(0, 1),
            label="Ground truth (0 solid, 1 discontinuity)",
            shrink=0.82,
        )
    fig.suptitle(
        f"{array.count}-element linear array; effective depth "
        f"{array.depth_mm:.2f} mm (cell-centered sampling)"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_stage4(config_path: Path, count: int | None = None) -> dict[str, Any]:
    """Generate/validate transducer positions and the geometry-layout figure."""
    config_path = config_path.resolve()
    root = config_path.parent
    config = load_config(config_path)
    grid = make_grid(config["domain"])
    selected_count = int(count or config["transducers"]["count"])
    array = _array_for_count(config, selected_count)
    case_masks: dict[str, NDArray[np.bool_]] = {}
    effective_positions: dict[str, NDArray[np.int64]] = {}
    for specimen in config["specimens"]:
        case = str(specimen["id"])
        mask, _ = _read_stage1_case(
            root / str(config["output"]["dataset_root"]), case, grid
        )
        indices = validate_positions_in_solid(grid, ~mask, array.positions_mm)
        case_masks[case] = mask
        effective_positions[case] = indices
    output_path = root / str(config["output"]["figures_root"]) / "transducer_layout.png"
    plot_transducer_layout(config, grid, case_masks, array, output_path)
    return {
        "count": array.count,
        "positions_mm": array.positions_mm.tolist(),
        "effective_depth_mm": array.depth_mm,
        "nearest_cell_indices_zyx": {key: value.tolist() for key, value in effective_positions.items()},
        "figure": output_path.relative_to(root).as_posix(),
    }


def _stable_hash(data: Any) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _write_checkpoint(
    path: Path,
    acquisition_hash: str,
    tx_index: int,
    trace_matrix: NDArray[np.float32],
    time_vector: NDArray[np.float64],
    runtime_s: float = 0.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with h5py.File(temporary, "w") as archive:
        archive.attrs["acquisition_hash"] = acquisition_hash
        archive.attrs["tx_index"] = tx_index
        archive.attrs["runtime_s"] = runtime_s
        archive.create_dataset("fmc_rx", data=trace_matrix, compression="gzip", compression_opts=1)
        archive.create_dataset("time", data=time_vector)
    temporary.replace(path)


def _read_checkpoint(
    path: Path, acquisition_hash: str | None, nrx: int, nt: int
) -> tuple[NDArray[np.float32], float] | None:
    if not path.is_file():
        return None
    try:
        with h5py.File(path, "r") as archive:
            if (
                (
                    acquisition_hash is not None
                    and archive.attrs.get("acquisition_hash") != acquisition_hash
                )
                or archive["fmc_rx"].shape != (nrx, nt)
                or archive["time"].shape != (nt,)
            ):
                return None
            data = archive["fmc_rx"][:]
            if not np.isfinite(data).all():
                return None
            return data.astype(np.float32, copy=False), float(archive.attrs.get("runtime_s", 0.0))
    except (OSError, KeyError):
        return None


def _existing_fmc(
    path: Path, external_hash: str, acquisition_hash: str | None = None
) -> tuple[NDArray[np.float32], NDArray[np.float64], NDArray[np.float64]] | None:
    if not path.is_file():
        return None
    try:
        with h5py.File(path, "r") as archive:
            if archive.attrs.get("external_hash") != external_hash:
                return None
            if not bool(archive.attrs.get("complete", False)):
                return None
            if (
                acquisition_hash is not None
                and archive.attrs.get("acquisition_hash") != acquisition_hash
            ):
                return None
            fmc = archive["fmc_raw"][:]
            positions = archive["transducer_positions"][:]
            time_vector = archive["time"][:]
            if (
                fmc.ndim != 3
                or positions.shape != (fmc.shape[0], 2)
                or not np.isfinite(fmc).all()
            ):
                return None
            return fmc, positions, time_vector
    except (OSError, KeyError):
        return None


def _case_acquisition_hash(external_hash: str, positions_mm: NDArray, mask: NDArray) -> str:
    return _stable_hash(
        {
            "external_hash": external_hash,
            "positions_mm": np.asarray(positions_mm, dtype=np.float64).tolist(),
            "mask_sha256": hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
        }
    )


def _write_fmc_file(
    path: Path,
    config: dict[str, Any],
    case: str,
    fmc: NDArray[np.float32],
    time_vector: NDArray[np.float64],
    positions_mm: NDArray[np.float64],
    mask: NDArray[np.bool_],
    grid: Grid,
    material: Any,
    external_hash: str,
    acquisition_hash: str,
    fmc_control: NDArray[np.float32] | None,
    pilot_runtime_s: float,
    pilot_warmup_runtime_s: float,
    runtime_policy: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    configuration_used = yaml.safe_load(yaml.safe_dump(config))
    configuration_used["transducers"]["count"] = int(positions_mm.shape[0])
    configuration_used["transducers"]["selected_positions_mm"] = positions_mm.tolist()
    configuration_used["transducers"]["selected_adjacent_spacings_mm"] = np.diff(
        positions_mm[:, 0]
    ).tolist()
    configuration_used["acquisition"]["runtime_policy_applied"] = runtime_policy
    configuration_yaml = yaml.safe_dump(
        configuration_used, sort_keys=False, allow_unicode=True
    )
    with h5py.File(temporary, "w") as archive:
        archive.attrs["complete"] = True
        archive.attrs["case_id"] = case
        archive.attrs["external_hash"] = external_hash
        archive.attrs["acquisition_hash"] = acquisition_hash
        archive.attrs["dx"] = grid.dx
        archive.attrs["dz"] = grid.dz
        archive.attrs["dt"] = float(time_vector[1] - time_vector[0]) if time_vector.size > 1 else 0
        archive.attrs["cp"] = material.cp
        archive.attrs["cs"] = material.cs
        archive.attrs["frequency"] = float(config["excitation"]["frequency_mhz"]) * 1e6
        archive.attrs["signal_units"] = "m/s"
        archive.attrs["receiver_component"] = "vz"
        archive.attrs["transducer_count"] = int(positions_mm.shape[0])
        archive.attrs["pilot_runtime_s"] = pilot_runtime_s
        archive.attrs["pilot_warmup_runtime_s"] = pilot_warmup_runtime_s
        archive.attrs["acquisition_hash"] = acquisition_hash
        if control_fmc is None:
            if "fmc_residual" in archive:
                del archive["fmc_residual"]
        else:
            raw = archive["fmc_raw"][:]
            if raw.shape != control_fmc.shape:
                raise ValueError("Stored FMC and D00 control shapes differ.")
            if "fmc_residual" in archive:
                del archive["fmc_residual"]
            archive.create_dataset(
                "fmc_residual",
                data=raw - control_fmc,
                compression="gzip",
                compression_opts=1,
            )
        archive.create_dataset("fmc_raw", data=fmc, compression="gzip", compression_opts=1)
        if fmc_control is not None:
            if fmc_control.shape != fmc.shape:
                raise ValueError("Control and defect FMC arrays must have identical shapes.")
            archive.create_dataset(
                "fmc_residual",
                data=fmc - fmc_control,
                compression="gzip",
                compression_opts=1,
            )
        archive.create_dataset("time", data=time_vector)
        archive.create_dataset("transducer_positions", data=positions_mm * 1e-3)
        archive.create_dataset("ground_truth", data=mask.astype(np.uint8), compression="gzip")
        archive.create_dataset(
            "configuration_used",
            data=configuration_yaml,
            dtype=h5py.string_dtype(encoding="utf-8"),
        )
    temporary.replace(path)


def _refresh_fmc_configuration(
    path: Path,
    config: dict[str, Any],
    positions_mm: NDArray[np.float64],
    runtime_policy: str,
    pilot_runtime_s: float,
    pilot_warmup_runtime_s: float,
    acquisition_hash: str,
    control_fmc: NDArray[np.float32] | None,
) -> None:
    configuration_used = yaml.safe_load(yaml.safe_dump(config))
    configuration_used["transducers"]["count"] = int(positions_mm.shape[0])
    configuration_used["transducers"]["selected_positions_mm"] = positions_mm.tolist()
    configuration_used["transducers"]["selected_adjacent_spacings_mm"] = np.diff(
        positions_mm[:, 0]
    ).tolist()
    configuration_used["acquisition"]["runtime_policy_applied"] = runtime_policy
    configuration_yaml = yaml.safe_dump(
        configuration_used, sort_keys=False, allow_unicode=True
    )
    with h5py.File(path, "r+") as archive:
        if "configuration_used" in archive:
            del archive["configuration_used"]
        archive.create_dataset(
            "configuration_used",
            data=configuration_yaml,
            dtype=h5py.string_dtype(encoding="utf-8"),
        )
        archive.attrs["transducer_count"] = int(positions_mm.shape[0])
        archive.attrs["pilot_runtime_s"] = pilot_runtime_s
        archive.attrs["pilot_warmup_runtime_s"] = pilot_warmup_runtime_s


def _external_configuration(config: dict[str, Any]) -> dict[str, Any]:
    excitation = {
        key: value
        for key, value in config["excitation"].items()
        if key not in {"x_mm", "z_mm"}
    }
    return {
        "domain": config["domain"],
        "material": config["material"],
        "solver": config["solver"],
        "excitation_template": excitation,
        "boundaries": config["boundaries"],
    }


def _features_for_trace(
    trace: NDArray[np.floating], time_vector: NDArray[np.float64], threshold_fraction: float
) -> dict[str, float | None]:
    values = np.asarray(trace, dtype=np.float64)
    if values.ndim != 1 or values.size != time_vector.size or not np.isfinite(values).all():
        raise ValueError("Trace/time vector is invalid or contains non-finite samples.")
    peak = float(np.max(np.abs(values)))
    rms = float(np.sqrt(np.mean(values**2)))
    signal_energy = float(np.trapezoid(values**2, time_vector))
    spectrum = np.abs(np.fft.rfft(values))
    frequencies = np.fft.rfftfreq(values.size, d=float(time_vector[1] - time_vector[0]))
    if spectrum.size > 1:
        spectrum[0] = 0.0
    spectrum_sum = float(np.sum(spectrum))
    dominant_frequency = float(frequencies[int(np.argmax(spectrum))]) if spectrum_sum else None
    centroid = float(np.sum(frequencies * spectrum) / spectrum_sum) if spectrum_sum else None
    arrival: float | None = None
    if peak > 0:
        crossings = np.flatnonzero(np.abs(values) >= threshold_fraction * peak)
        if crossings.size:
            arrival = float(time_vector[crossings[0]])
    return {
        "amplitude_max_abs_m_s": peak,
        "rms_m_s": rms,
        "signal_energy_m2_s": signal_energy,
        "dominant_frequency_hz": dominant_frequency,
        "spectral_centroid_hz": centroid,
        "arrival_time_s": arrival,
    }


def _case_features(
    case: str,
    raw: NDArray[np.float32],
    residual: NDArray[np.float32] | None,
    time_vector: NDArray[np.float64],
    threshold_fraction: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for tx in range(raw.shape[0]):
        for rx in range(raw.shape[1]):
            features = _features_for_trace(raw[tx, rx], time_vector, threshold_fraction)
            row: dict[str, Any] = {"case_id": case, "tx": tx + 1, "rx": rx + 1}
            row.update(features)
            if residual is not None:
                residual_features = _features_for_trace(
                    residual[tx, rx], time_vector, threshold_fraction
                )
                control_energy = float(
                    _features_for_trace(raw[tx, rx] - residual[tx, rx], time_vector, threshold_fraction)[
                        "signal_energy_m2_s"
                    ]
                )
                row["residual_amplitude_max_abs_m_s"] = residual_features[
                    "amplitude_max_abs_m_s"
                ]
                row["residual_energy_m2_s"] = residual_features["signal_energy_m2_s"]
                row["residual_energy_ratio"] = (
                    residual_features["signal_energy_m2_s"] / control_energy
                    if control_energy > 0
                    else None
                )
            else:
                row["residual_amplitude_max_abs_m_s"] = None
                row["residual_energy_m2_s"] = None
                row["residual_energy_ratio"] = None
            rows.append(row)
    return rows


def _simulate_transmitter(
    grid: Grid,
    material: Any,
    stability: StabilityResult,
    config: dict[str, Any],
    position_mm: NDArray[np.float64],
    receivers_mm: NDArray[np.float64],
    source: StressRateSource,
    solid_mask: NDArray[np.bool_],
    coefficients: Any,
    damping: dict[str, NDArray[np.floating]],
    workspace: FDTDWorkspace,
    source_wavelet: NDArray[np.float64],
) -> tuple[NDArray[np.float32], float]:
    source_config = source_for_transducer(config["excitation"], position_mm)
    receiver_config = [
        {"x_mm": float(position[0]), "z_mm": float(position[1])}
        for position in receivers_mm
    ]
    result = run_fdtd(
        grid,
        material,
        stability,
        source_config,
        receiver_config,
        config["boundaries"],
        dtype_name="float32",
        show_progress=False,
        solid_mask=solid_mask,
        prepared_coefficients=coefficients,
        prepared_damping=damping,
        workspace=workspace,
        record_snapshots=False,
        record_energy=False,
        precomputed_source=source,
        source_wavelet=source_wavelet,
    )
    traces = result.receiver_vz.T.copy()
    if not all(
        np.isfinite(field).all()
        for field in (result.vx, result.vz, result.sxx, result.szz, result.sxz, traces)
    ):
        raise FloatingPointError("FDTD produced NaN or Inf during an FMC transmitter firing.")
    return traces, result.runtime_s


def _load_fmc_details(path: Path) -> tuple[NDArray, NDArray, NDArray, str, str] | None:
    if not path.is_file():
        return None
    try:
        with h5py.File(path, "r") as archive:
            raw = archive["fmc_raw"][:]
            positions = archive["transducer_positions"][:]
            time_vector = archive["time"][:]
            residual = archive["fmc_residual"][:] if "fmc_residual" in archive else None
            return (
                raw,
                positions,
                time_vector,
                str(archive.attrs["external_hash"]),
                str(archive.attrs["acquisition_hash"]),
            )
    except (OSError, KeyError):
        return None


def _save_features(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = (
        "case_id",
        "tx",
        "rx",
        "amplitude_max_abs_m_s",
        "rms_m_s",
        "signal_energy_m2_s",
        "dominant_frequency_hz",
        "spectral_centroid_hz",
        "arrival_time_s",
        "residual_amplitude_max_abs_m_s",
        "residual_energy_m2_s",
        "residual_energy_ratio",
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _update_metadata(
    path: Path,
    case_outputs: dict[str, str],
    count: int,
    nt: int,
    dt: float,
    positions_m: NDArray[np.float64],
) -> None:
    if not path.is_file():
        raise FileNotFoundError("Run stage 1 before FMC so metadata.csv exists.")
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        original_fields = list(reader.fieldnames or [])
        rows = list(reader)
    extra_fields = (
        "fmc_path",
        "transducer_count",
        "fmc_trace_count",
        "nt",
        "dt_s",
        "transducer_positions_m",
    )
    original_fields = [field for field in original_fields if field not in extra_fields]
    for row in rows:
        case = row["id"]
        row.update(
            {
                "fmc_path": case_outputs.get(case, ""),
                "transducer_count": count,
                "fmc_trace_count": count * count if case in case_outputs else "",
                "nt": nt,
                "dt_s": dt,
                "transducer_positions_m": json.dumps(positions_m.tolist()),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=original_fields + list(extra_fields))
        writer.writeheader()
        writer.writerows(rows)


def _plot_fmc_products(
    root: Path,
    config: dict[str, Any],
    grid: Grid,
    case_masks: dict[str, NDArray[np.bool_]],
    array: LinearArray,
    raw_signals: dict[str, NDArray[np.float32]],
    residual_signals: dict[str, NDArray[np.float32]],
    time_vector: NDArray[np.float64],
    feature_rows: list[dict[str, Any]],
) -> list[Path]:
    figures_root = root / str(config["output"]["figures_root"])
    figures_root.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    plot_geometry_comparison(case_masks, grid, figures_root / "geometry_comparison")
    files.append(figures_root / "geometry_comparison.png")
    files.append(figures_root / "velocity_validation.png")

    max_tx = array.count // 2
    max_rx = array.count // 2
    colors = {"D00": "#222222", "D01": "#c43c39", "D02": "#2b6f9c", "D03": "#36825b"}
    time_us = time_vector * 1e6

    fig, axis = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    for case, fmc in raw_signals.items():
        axis.plot(time_us, fmc[max_tx, max_rx], label=case, color=colors.get(case))
    axis.set(title=f"A-scan (TX{max_tx + 1}, RX{max_rx + 1}; raw)", xlabel="Time (µs)", ylabel="vz (m/s)")
    axis.grid(True, alpha=0.25)
    axis.legend()
    path = figures_root / "ascan_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    files.append(path)

    fig, axis = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    for case, fmc in residual_signals.items():
        axis.plot(time_us, fmc[max_tx, max_rx], label=f"{case} - D00", color=colors.get(case))
    axis.set(title=f"FMC residual A-scan (TX{max_tx + 1}, RX{max_rx + 1})", xlabel="Time (µs)", ylabel="Δvz (m/s)")
    axis.grid(True, alpha=0.25)
    axis.legend()
    path = figures_root / "residual_signals.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    files.append(path)

    fig, axis = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    frequency_mhz = np.fft.rfftfreq(time_vector.size, d=time_vector[1] - time_vector[0]) / 1e6
    for case, fmc in raw_signals.items():
        spectrum = np.abs(np.fft.rfft(fmc[max_tx, max_rx].astype(np.float64)))
        axis.plot(frequency_mhz, spectrum, label=case, color=colors.get(case))
    axis.set(
        title=f"Amplitude spectrum (TX{max_tx + 1}, RX{max_rx + 1})",
        xlabel="Frequency (MHz)",
        ylabel="|FFT(vz)| (m/s, unnormalized)",
        xlim=(0, float(config["solver"]["bandwidth_factor"]) * float(config["excitation"]["frequency_mhz"]) * 1.5),
    )
    axis.grid(True, alpha=0.25)
    axis.legend()
    path = figures_root / "spectral_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    files.append(path)

    case_names = list(raw_signals)
    max_velocity = max(float(np.max(np.abs(fmc))) for fmc in raw_signals.values())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    image = None
    transducer_x = array.positions_mm[:, 0]
    for axis, case in zip(axes.flat, case_names):
        bscan = raw_signals[case][max_tx]
        image = axis.pcolormesh(
            transducer_x,
            time_us,
            bscan.T,
            cmap="RdBu_r",
            vmin=-max_velocity,
            vmax=max_velocity,
            shading="auto",
        )
        axis.set(title=f"{case}, TX{max_tx + 1}", xlabel="Receiver x (mm)", ylabel="Time (µs)")
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), label="vz (m/s)", shrink=0.86)
    path = figures_root / "bscan_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    files.append(path)

    matrix_maximum = max(
        float(np.max(np.max(np.abs(fmc), axis=2))) for fmc in raw_signals.values()
    )
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)
    image = None
    for axis, case in zip(axes.flat, case_names):
        matrix = np.max(np.abs(raw_signals[case]), axis=2)
        image = axis.imshow(
            matrix,
            origin="lower",
            interpolation="nearest",
            cmap="viridis",
            vmin=0,
            vmax=matrix_maximum,
        )
        axis.set(title=case, xlabel="RX index", ylabel="TX index")
        axis.set_xticks(np.arange(array.count), np.arange(1, array.count + 1))
        axis.set_yticks(np.arange(array.count), np.arange(1, array.count + 1))
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), label="max |vz| (m/s)", shrink=0.86)
    path = figures_root / "fmc_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    files.append(path)

    by_case = {
        case: [row for row in feature_rows if row["case_id"] == case]
        for case in case_names
    }
    mean_peak = [
        float(np.mean([row["amplitude_max_abs_m_s"] for row in by_case[case]]))
        for case in case_names
    ]
    mean_residual_ratio = [
        float(
            np.nanmean(
                [
                    row["residual_energy_ratio"]
                    for row in by_case[case]
                    if row["residual_energy_ratio"] is not None
                ]
            )
        )
        if any(row["residual_energy_ratio"] is not None for row in by_case[case])
        else 0.0
        for case in case_names
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    axes[0].bar(case_names, mean_peak, color=[colors.get(case) for case in case_names])
    axes[0].set(title="Mean raw peak amplitude", ylabel="Mean max |vz| (m/s)", xlabel="Case")
    axes[1].bar(case_names, mean_residual_ratio, color=[colors.get(case) for case in case_names])
    axes[1].set(title="Mean residual/control signal energy", ylabel="Dimensionless ratio", xlabel="Case")
    path = figures_root / "feature_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    files.append(path)

    plot_transducer_layout(
        config,
        grid,
        case_masks,
        array,
        figures_root / "transducer_layout.png",
    )
    files.append(figures_root / "transducer_layout.png")
    return files


def _read_runtime(path: Path, attribute: str = "pilot_runtime_s") -> float:
    try:
        with h5py.File(path, "r") as archive:
            return float(archive.attrs.get(attribute, 0.0))
    except (OSError, KeyError):
        return 0.0


def _fmc_matches(
    path: Path,
    external_hash: str,
    case: str,
    mask: NDArray[np.bool_],
    expected_shape: tuple[int, int, int],
    expected_time: NDArray[np.float64],
    expected_positions_m: NDArray[np.float64],
) -> NDArray[np.float32] | None:
    stored = _existing_fmc(path, external_hash)
    if stored is None:
        return None
    fmc, positions_m, time_vector = stored
    if (
        fmc.shape != expected_shape
        or positions_m.shape != expected_positions_m.shape
        or time_vector.shape != expected_time.shape
        or not np.allclose(positions_m, expected_positions_m, rtol=0, atol=1e-12)
        or not np.allclose(time_vector, expected_time, rtol=0, atol=1e-15)
    ):
        return None
    try:
        with h5py.File(path, "r") as archive:
            if (
                str(archive.attrs.get("case_id", "")) != case
                or archive.attrs.get("signal_units") != "m/s"
                or archive.attrs.get("receiver_component") != "vz"
                or not np.array_equal(archive["ground_truth"][:], mask.astype(np.uint8))
            ):
                return None
    except (OSError, KeyError):
        return None
    return fmc


def _acquisition_array(
    config: dict[str, Any], count: int, positions_mm: NDArray[np.float64] | None = None
) -> LinearArray:
    regular = _array_for_count(config, count)
    if positions_mm is None:
        return regular
    return LinearArray(
        positions_mm=np.asarray(positions_mm, dtype=np.float64),
        center_x_mm=float(np.mean(positions_mm[:, 0])),
        depth_mm=float(np.mean(positions_mm[:, 1])),
        separation_mm=regular.separation_mm,
    )


def _summary_markdown(summary: dict[str, Any]) -> str:
    validation = summary["validation"]["numerical_longitudinal"]
    lines = [
        "# CIMM 2027 — resumen de etapas 3–5",
        "",
        "Resultados generados por simulación numérica; no son datos experimentales.",
        "",
        "## Validación",
        "",
        f"- Velocidad P teórica: {validation['theoretical_cp_m_s']:.3f} m/s",
        f"- Velocidad P numérica: {validation['numerical_cp_m_s']:.3f} m/s",
        f"- Error relativo: {validation['relative_error_percent']:.4f}%",
        f"- Método de llegada: {validation['method']}",
        f"- Sensibilidad de malla (diferencia entre dos mallas): "
        f"{summary['validation']['resolution_sensitivity']['relative_speed_difference_percent']:.3f}%",
        "",
        "## FMC",
        "",
        f"- Casos completados: {summary['completed_cases']}",
        f"- Trazas FMC guardadas: {summary['fmc_trace_count']}",
        f"- Elementos del arreglo: {summary['transducer_count']}",
        f"- Separaciones Tx adyacentes (mm): {summary['transducer_adjacent_spacings_mm']}",
        f"- Duración simulada: {summary['simulation_time_us']:.3f} µs "
        f"({summary['nt']} pasos, dt={summary['dt_ns']:.6f} ns)",
        f"- Tiempo de etapa FMC (adquisición y exportación): {summary['fmc_runtime_s']:.2f} s "
        f"(pared de esta ejecución: {summary['fmc_acquisition_wall_s']:.2f} s)",
        f"- Proyección FMC: {summary['estimated_full_runtime_s']:.2f} s para "
        f"{summary['configured_transducer_count']} elementos; política de presupuesto: "
        f"{summary['runtime_policy']}",
        f"- Tiempo estacionario por disparo medido: "
        f"{summary['steady_state_transmitter_runtime_s']:.2f} s",
        "",
        "| Caso | A-scan: media de pico (m/s) | Residual: media de energía/control |",
        "|---|---:|---:|",
    ]
    for case, values in summary["features_summary"].items():
        ratio = values["mean_residual_energy_ratio"]
        ratio_text = "—" if ratio is None else f"{ratio:.6g}"
        lines.append(
            f"| {case} | {values['mean_raw_peak_m_s']:.6g} | {ratio_text} |"
        )
    lines.extend(
        [
            "",
            "La integral de `vz² dt` es una **energía de señal** con unidades m²/s; "
            "no representa por sí misma energía mecánica en joules.",
            "",
            "## Limitaciones",
            "",
            "- Las cavidades son geometrías idealizadas de etapa 1, no defectos formados físicamente.",
            "- Las interfaces sólido-vacío se representan sobre una malla escalonada por centros de celda; "
            "no hay geometría subcelda.",
            "- El sponge es absorbente aproximado, no una PML.",
            "- Dos resoluciones solo dan sensibilidad preliminar, no convergencia formal.",
            "- Los datos son sintéticos y no están validados experimentalmente.",
            "- No se implementaron FMC de laboratorio, TFM ni clasificación.",
            "",
        ]
    )
    return "\n".join(lines)


def run_stage5(config_path: Path, validation: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run resumable sequential FMC for every configured specimen and export products."""
    started_at = time.perf_counter()
    config_path = config_path.resolve()
    root = config_path.parent
    config = load_config(config_path)
    previous_summary_path = root / "results" / "summary.json"
    try:
        previous_summary = json.loads(
            previous_summary_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        previous_summary = None
    if validation is None:
        validation = run_stage3(config_path)
    speed_error = float(
        validation["numerical_longitudinal"]["relative_error_percent"]
    )
    interface_passed = bool(validation["planar_void_interface"]["passed"])
    if speed_error > 5.0 or not interface_passed:
        raise RuntimeError(
            "FMC is blocked: stage-3 first-break accuracy must be <=5% and "
            "the planar solid-vacuum interface test must pass."
        )

    grid = make_grid(config["domain"])
    material_config = config["material"]
    material = isotropic_material(
        float(material_config["rho_kg_m3"]),
        float(material_config["E_Pa"]),
        float(material_config["nu"]),
    )
    solver_config = config["solver"]
    excitation_config = config["excitation"]
    stability = assess_stability(
        grid,
        material.cp,
        material.cs,
        float(excitation_config["frequency_mhz"]) * 1e6,
        float(solver_config["simulation_time_us"]) * 1e-6,
        float(solver_config["cfl_factor"]),
        float(solver_config["bandwidth_factor"]),
        float(solver_config["minimum_points_per_wavelength"]),
        float(solver_config["preferred_points_per_wavelength"]),
    )
    time_vector = (np.arange(stability.nt, dtype=np.float64) + 0.5) * stability.dt
    source_time_vector = (
        np.arange(stability.nt, dtype=np.float64) + 1.0
    ) * stability.dt
    dataset_root = root / str(config["output"]["dataset_root"])
    signal_root = dataset_root / "signals"
    checkpoint_root = signal_root / ".checkpoints"
    signal_root.mkdir(parents=True, exist_ok=True)
    metadata_path = dataset_root / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError("Run stage 1 before FMC so stage-1 maps and metadata exist.")

    cases = [str(specimen["id"]) for specimen in config["specimens"]]
    case_masks: dict[str, NDArray[np.bool_]] = {}
    for case in cases:
        case_masks[case], _ = _read_stage1_case(dataset_root, case, grid)

    external_config = _external_configuration(config)
    external_hash = _stable_hash(external_config)
    configured_count = int(config["transducers"]["count"])
    full_array = _array_for_count(config, configured_count)
    configured_positions = full_array.positions_mm
    data_paths = {case: signal_root / f"{case}_fmc.h5" for case in cases}

    selected_positions: NDArray[np.float64] | None = None
    pilot_runtime_s = 0.0
    pilot_warmup_runtime_s = 0.0
    steady_state_transmitter_runtime_s = 0.0
    saved_d00 = _existing_fmc(data_paths["D00"], external_hash)
    if saved_d00 is not None:
        candidate_fmc, candidate_positions_m, candidate_time = saved_d00
        if (
            candidate_fmc.shape[2] == stability.nt
            and candidate_time.shape == time_vector.shape
            and np.allclose(candidate_time, time_vector, rtol=0, atol=1e-15)
            and candidate_positions_m.shape[0] in {4, configured_count}
        ):
            selected_positions = candidate_positions_m * 1e3
            if candidate_positions_m.shape[0] == configured_count and np.allclose(
                selected_positions, configured_positions, rtol=0, atol=1e-9
            ):
                pass
            elif candidate_positions_m.shape[0] == 4:
                expected_indices = np.rint(
                    np.linspace(0, configured_count - 1, 4)
                ).astype(np.int64)
                if not np.allclose(
                    selected_positions,
                    configured_positions[expected_indices],
                    rtol=0,
                    atol=1e-9,
                ):
                    selected_positions = None
            else:
                selected_positions = None
            if selected_positions is not None:
                pilot_warmup_runtime_s = _read_runtime(
                    data_paths["D00"], "pilot_warmup_runtime_s"
                )
                if pilot_warmup_runtime_s <= 0:
                    pilot_warmup_runtime_s = _read_runtime(data_paths["D00"])
                pilot_runtime_s = pilot_warmup_runtime_s

    if selected_positions is None:
        pilot_mask = ~case_masks["D00"]
        validate_positions_in_solid(grid, pilot_mask, configured_positions)
        dtype = np.dtype("float32")
        d00_coefficients = interpolate_homogeneous_coefficients(
            grid, material, dtype, pilot_mask
        )
        d00_damping = boundary_factors(
            str(config["boundaries"]["mode"]),
            grid,
            stability.dt,
            material.cp,
            int(config["boundaries"].get("sponge_cells", 30)),
            float(config["boundaries"].get("reflection_target", 1e-3)),
            dtype,
        )
        workspace = make_fdtd_workspace(grid, "float32")
        wavelet = np.asarray(
            ricker_wavelet(
                source_time_vector,
                float(excitation_config["frequency_mhz"]) * 1e6,
                float(excitation_config["t0_cycles"])
                / (float(excitation_config["frequency_mhz"]) * 1e6),
            ),
            dtype=np.float64,
        )
        first_source_config = source_for_transducer(
            excitation_config, configured_positions[0]
        )
        first_source = make_stress_rate_source(grid, first_source_config, dtype)
        pilot_hash = _stable_hash(
            {
                "external_hash": external_hash,
                "pilot_position_mm": configured_positions[0].tolist(),
                "pilot_receiver_positions_mm": configured_positions.tolist(),
            }
        )
        pilot_path = checkpoint_root / f"pilot_{pilot_hash[:16]}.h5"
        cached_pilot = _read_checkpoint(
            pilot_path, pilot_hash, configured_count, stability.nt
        )
        if cached_pilot is None:
            pilot_result = run_fdtd(
                grid,
                material,
                stability,
                first_source_config,
                [
                    {"x_mm": float(x), "z_mm": float(z)}
                    for x, z in configured_positions
                ],
                config["boundaries"],
                dtype_name="float32",
                show_progress=False,
                solid_mask=pilot_mask,
                prepared_coefficients=d00_coefficients,
                prepared_damping=d00_damping,
                workspace=workspace,
                record_snapshots=False,
                record_energy=False,
                precomputed_source=first_source,
                source_wavelet=wavelet,
            )
            pilot_matrix = pilot_result.receiver_vz.T.copy()
            if not all(
                np.isfinite(field).all()
                for field in (
                    pilot_result.vx,
                    pilot_result.vz,
                    pilot_result.sxx,
                    pilot_result.szz,
                    pilot_result.sxz,
                    pilot_matrix,
                )
            ):
                raise FloatingPointError("The FMC pilot produced NaN or Inf.")
            pilot_runtime_s = pilot_result.runtime_s
            _write_checkpoint(
                pilot_path,
                pilot_hash,
                0,
                pilot_matrix,
                time_vector,
                pilot_runtime_s,
            )
        else:
            pilot_matrix, pilot_runtime_s = cached_pilot
        pilot_warmup_runtime_s = pilot_runtime_s

        emergency_indices = np.rint(
            np.linspace(0, configured_count - 1, 4)
        ).astype(np.int64)
        benchmark_source_index = int(emergency_indices[1])
        benchmark_hash = _stable_hash(
            {
                "external_hash": external_hash,
                "benchmark_position_mm": configured_positions[
                    benchmark_source_index
                ].tolist(),
                "benchmark_receiver_positions_mm": configured_positions.tolist(),
            }
        )
        benchmark_path = checkpoint_root / f"pilot_benchmark_{benchmark_hash[:16]}.h5"
        cached_benchmark = _read_checkpoint(
            benchmark_path, benchmark_hash, configured_count, stability.nt
        )
        if cached_benchmark is None:
            benchmark_position = configured_positions[benchmark_source_index]
            benchmark_source = make_stress_rate_source(
                grid,
                source_for_transducer(excitation_config, benchmark_position),
                dtype,
            )
            benchmark_traces, benchmark_runtime_s = _simulate_transmitter(
                grid,
                material,
                stability,
                config,
                benchmark_position,
                configured_positions,
                benchmark_source,
                pilot_mask,
                d00_coefficients,
                d00_damping,
                workspace,
                wavelet,
            )
            _write_checkpoint(
                benchmark_path,
                benchmark_hash,
                benchmark_source_index,
                benchmark_traces,
                time_vector,
                benchmark_runtime_s,
            )
        else:
            benchmark_traces, benchmark_runtime_s = cached_benchmark
        if benchmark_runtime_s > 0:
            steady_state_transmitter_runtime_s = benchmark_runtime_s
        if steady_state_transmitter_runtime_s <= 0:
            steady_state_transmitter_runtime_s = pilot_runtime_s

        budget_s = float(config["acquisition"]["runtime_budget_seconds"])
        estimated_full_runtime_s = pilot_runtime_s + max(
            0, len(cases) * configured_count - 1
        ) * steady_state_transmitter_runtime_s
        count = configured_count
        runtime_policy = "configured array retained"
        emergency_count = int(config["acquisition"].get("emergency_count", 4))
        if (
            estimated_full_runtime_s > budget_s
            and configured_count > emergency_count
            and emergency_count != 4
        ):
            raise ValueError("The configured emergency array size must be exactly 4.")
        if estimated_full_runtime_s > budget_s and configured_count > emergency_count:
            count = emergency_count
            runtime_policy = "reduced to the 4-element emergency array"
        selected_indices = np.rint(np.linspace(0, configured_count - 1, count)).astype(
            np.int64
        )
        selected_positions = configured_positions[selected_indices]
        receiver_indices = selected_indices
        array = _acquisition_array(config, count, selected_positions)

        if count == configured_count:
            first_pilot_traces = pilot_matrix
        else:
            first_pilot_traces = pilot_matrix[receiver_indices]
        first_acq_hash = _case_acquisition_hash(
            external_hash, selected_positions, case_masks["D00"]
        )
        _write_checkpoint(
            checkpoint_root / "D00_tx_01.h5",
            first_acq_hash,
            0,
            first_pilot_traces,
            time_vector,
            pilot_runtime_s,
        )
        benchmark_slot = np.flatnonzero(selected_indices == benchmark_source_index)
        if benchmark_slot.size:
            slot = int(benchmark_slot[0])
            _write_checkpoint(
                checkpoint_root / f"D00_tx_{slot + 1:02d}.h5",
                first_acq_hash,
                slot,
                benchmark_traces[selected_indices],
                time_vector,
                benchmark_runtime_s,
            )
    else:
        count = int(selected_positions.shape[0])
        array = _acquisition_array(config, count, selected_positions)
        runtime_policy = (
            f"reusing existing {count}-element acquisition"
            if count == configured_count
            else f"reusing existing {count}-element emergency acquisition"
        )
        d00_hash = _case_acquisition_hash(
            external_hash, selected_positions, case_masks["D00"]
        )
        saved_firing_times: list[float] = []
        for tx in range(1, count):
            firing = _read_checkpoint(
                checkpoint_root / f"D00_tx_{tx + 1:02d}.h5",
                d00_hash,
                count,
                stability.nt,
            )
            if firing is not None and firing[1] > 0:
                saved_firing_times.append(firing[1])
        if saved_firing_times:
            steady_state_transmitter_runtime_s = float(
                np.median(saved_firing_times)
            )
        if steady_state_transmitter_runtime_s <= 0:
            steady_state_transmitter_runtime_s = pilot_runtime_s
        estimated_full_runtime_s = pilot_runtime_s + max(
            0, len(cases) * configured_count - 1
        ) * steady_state_transmitter_runtime_s
        wavelet = np.asarray(
            ricker_wavelet(
                source_time_vector,
                float(excitation_config["frequency_mhz"]) * 1e6,
                float(excitation_config["t0_cycles"])
                / (float(excitation_config["frequency_mhz"]) * 1e6),
            ),
            dtype=np.float64,
        )
        workspace = make_fdtd_workspace(grid, "float32")

    for case in cases:
        validate_positions_in_solid(grid, ~case_masks[case], selected_positions)
    source_profiles = [
        make_stress_rate_source(
            grid,
            source_for_transducer(excitation_config, position),
            np.dtype("float32"),
        )
        for position in selected_positions
    ]
    positions_m = selected_positions * 1e-3
    count = array.count
    final_shape = (count, count, stability.nt)
    raw_signals: dict[str, NDArray[np.float32]] = {}
    residual_signals: dict[str, NDArray[np.float32]] = {}
    output_paths: dict[str, str] = {}
    case_hashes = {
        case: _case_acquisition_hash(external_hash, selected_positions, case_masks[case])
        for case in cases
    }

    # The control case is always handled first, irrespective of configuration order.
    ordered_cases = ["D00"] + [case for case in cases if case != "D00"]
    acquisition_started = time.perf_counter()
    all_cases_reused = True
    control_fmc: NDArray[np.float32] | None = None
    for case in ordered_cases:
        target = data_paths[case]
        completed = _fmc_matches(
            target,
            external_hash,
            case,
            case_masks[case],
            final_shape,
            time_vector,
            positions_m,
        )
        if completed is not None:
            raw_signals[case] = completed
            _refresh_fmc_configuration(
                target,
                config,
                selected_positions,
                runtime_policy,
                pilot_runtime_s,
                pilot_warmup_runtime_s,
                case_hashes[case],
                None if case == "D00" else control_fmc,
            )
            output_paths[case] = target.relative_to(root).as_posix()
            if case == "D00":
                control_fmc = completed
            continue

        all_cases_reused = False
        fmc = np.empty(final_shape, dtype=np.float32)
        solid_mask = ~case_masks[case]
        coefficients = interpolate_homogeneous_coefficients(
            grid, material, np.dtype("float32"), solid_mask
        )
        damping = boundary_factors(
            str(config["boundaries"]["mode"]),
            grid,
            stability.dt,
            material.cp,
            int(config["boundaries"].get("sponge_cells", 30)),
            float(config["boundaries"].get("reflection_target", 1e-3)),
            np.dtype("float32"),
        )
        case_workspace = workspace
        tx_progress = tqdm(
            range(count),
            desc=f"FMC {case}",
            unit="tx",
            disable=not bool(config["acquisition"].get("show_progress", True)),
        )
        for tx in tx_progress:
            checkpoint_path = checkpoint_root / f"{case}_tx_{tx + 1:02d}.h5"
            saved = _read_checkpoint(
                checkpoint_path, case_hashes[case], count, stability.nt
            )
            if saved is not None:
                traces, runtime_s = saved
            else:
                result_traces, runtime_s = _simulate_transmitter(
                    grid,
                    material,
                    stability,
                    config,
                    selected_positions[tx],
                    selected_positions,
                    source_profiles[tx],
                    solid_mask,
                    coefficients,
                    damping,
                    case_workspace,
                    wavelet,
                )
                traces = result_traces
                _write_checkpoint(
                    checkpoint_path,
                    case_hashes[case],
                    tx,
                    traces,
                    time_vector,
                    runtime_s,
                )
            fmc[tx] = traces

        control = None if case == "D00" else control_fmc
        if case != "D00" and control is None:
            raise RuntimeError("D00 must be acquired before defect residuals are calculated.")
        _write_fmc_file(
            target,
            config,
            case,
            fmc,
            time_vector,
            selected_positions,
            case_masks[case],
            grid,
            material,
            external_hash,
            case_hashes[case],
            control,
            pilot_runtime_s,
            pilot_warmup_runtime_s,
            runtime_policy,
        )
        raw_signals[case] = fmc
        if case == "D00":
            control_fmc = fmc
        else:
            residual_signals[case] = fmc - control_fmc
        output_paths[case] = target.relative_to(root).as_posix()

    if control_fmc is None:
        raise RuntimeError("D00 control FMC is missing after acquisition.")
    for case in ordered_cases:
        if case == "D00":
            continue
        residual_signals[case] = raw_signals[case] - control_fmc
    feature_rows: list[dict[str, Any]] = []
    for case in ordered_cases:
        residual = residual_signals.get(case)
        feature_rows.extend(
            _case_features(
                case,
                raw_signals[case],
                residual,
                time_vector,
                float(config["acquisition"]["arrival_threshold_fraction"]),
            )
        )
    features_path = dataset_root / "features.csv"
    _save_features(features_path, feature_rows)
    _update_metadata(
        metadata_path,
        output_paths,
        count,
        stability.nt,
        stability.dt,
        positions_m,
    )
    figure_paths = _plot_fmc_products(
        root,
        config,
        grid,
        case_masks,
        array,
        raw_signals,
        residual_signals,
        time_vector,
        feature_rows,
    )

    fmc_acquisition_wall_s = time.perf_counter() - acquisition_started
    fmc_runtime_s = fmc_acquisition_wall_s
    total_pipeline_runtime_s = time.perf_counter() - started_at
    previous_paths_match = (
        isinstance(previous_summary, dict)
        and previous_summary.get("cases") == ordered_cases
        and previous_summary.get("fmc_files") == output_paths
        and previous_summary.get("transducer_count") == count
    )
    if all_cases_reused and previous_paths_match:
        pilot_runtime_s = float(previous_summary.get("pilot_runtime_s", pilot_runtime_s))
        pilot_warmup_runtime_s = float(
            previous_summary.get("pilot_warmup_runtime_s", pilot_warmup_runtime_s)
        )
        steady_state_transmitter_runtime_s = float(
            previous_summary.get("fmc_runtime_s", fmc_runtime_s)
            / max(1, len(cases) * count - 1)
        )
        estimated_full_runtime_s = pilot_runtime_s + max(
            0, len(cases) * configured_count - 1
        ) * steady_state_transmitter_runtime_s
        fmc_runtime_s = float(previous_summary.get("fmc_runtime_s", fmc_runtime_s))
        runtime_policy = str(previous_summary.get("runtime_policy", runtime_policy))
        total_pipeline_runtime_s = float(
            previous_summary.get("total_pipeline_runtime_s", total_pipeline_runtime_s)
        )
    features_summary: dict[str, dict[str, float | None]] = {}
    for case in ordered_cases:
        rows = [row for row in feature_rows if row["case_id"] == case]
        ratios = [
            float(row["residual_energy_ratio"])
            for row in rows
            if row["residual_energy_ratio"] is not None
        ]
        features_summary[case] = {
            "mean_raw_peak_m_s": float(
                np.mean([row["amplitude_max_abs_m_s"] for row in rows])
            ),
            "mean_residual_energy_ratio": float(np.mean(ratios)) if ratios else None,
            "maximum_residual_peak_m_s": (
                float(
                    np.max(
                        [
                            row["residual_amplitude_max_abs_m_s"]
                            for row in rows
                            if row["residual_amplitude_max_abs_m_s"] is not None
                        ]
                    )
                )
                if ratios
                else None
            ),
        }

    summary = {
        "project": "XIII CIMM 2027",
        "stages": [3, 4, 5],
        "data_origin": "synthetic numerical FDTD; not experimental",
        "validation": validation,
        "theoretical_cp_m_s": material.cp,
        "theoretical_cs_m_s": material.cs,
        "dt_s": stability.dt,
        "dt_ns": stability.dt * 1e9,
        "nt": stability.nt,
        "simulation_time_us": stability.simulated_time * 1e6,
        "configured_transducer_count": configured_count,
        "transducer_count": count,
        "transducer_positions_mm": selected_positions.tolist(),
        "transducer_positions_m": positions_m.tolist(),
        "transducer_adjacent_spacings_mm": np.diff(
            selected_positions[:, 0]
        ).tolist(),
        "effective_depth_mm": array.depth_mm,
        "runtime_policy": runtime_policy,
        "pilot_runtime_s": pilot_runtime_s,
        "pilot_warmup_runtime_s": pilot_warmup_runtime_s,
        "steady_state_transmitter_runtime_s": steady_state_transmitter_runtime_s,
        "estimated_full_runtime_s": estimated_full_runtime_s,
        "fmc_runtime_s": fmc_runtime_s,
        "fmc_acquisition_wall_s": fmc_acquisition_wall_s,
        "total_pipeline_runtime_s": total_pipeline_runtime_s,
        "summary_refresh_runtime_s": time.perf_counter() - started_at,
        "completed_cases": len(raw_signals),
        "fmc_trace_count": len(raw_signals) * count * count,
        "cases": ordered_cases,
        "fmc_files": output_paths,
        "features_csv": features_path.relative_to(root).as_posix(),
        "metadata_csv": metadata_path.relative_to(root).as_posix(),
        "figures": [path.relative_to(root).as_posix() for path in figure_paths],
        "features_summary": features_summary,
        "signal_energy_note": "Integral of vz^2 dt (m^2/s), not mechanical energy in joules.",
        "limitations": [
            "Stair-stepped solid-vacuum interfaces use cell-center masks and are not subcell accurate.",
            "The sponge layer is not a perfectly matched layer.",
            "Two-grid sensitivity is not a formal convergence study.",
            "No experimental validation, TFM, or defect classification was performed.",
        ],
    }
    results_root = root / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    (results_root / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    (results_root / "summary.md").write_text(
        _summary_markdown(summary), encoding="utf-8"
    )
    return summary
