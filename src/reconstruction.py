"""Total Focusing Method reconstruction from previously captured FMC data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml
from numpy.typing import NDArray
from scipy.signal import hilbert

from src.dataset import load_config


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class FMCData:
    """Validated FMC data and acquisition metadata, with all coordinates in SI."""

    case_id: str
    raw: NDArray[np.float32]
    residual: NDArray[np.float32] | None
    time_s: FloatArray
    positions_m: FloatArray
    ground_truth: NDArray[np.uint8]
    cp_m_s: float
    cs_m_s: float
    dx_m: float
    dz_m: float
    dt_s: float
    configuration: dict[str, Any]


@dataclass(frozen=True)
class TFMResult:
    """Signed coherent TFM field and magnitude of coherently summed analytic data."""

    coherent: FloatArray
    envelope: FloatArray


def load_fmc(path: Path, expected_case: str | None = None) -> FMCData:
    """Read and validate an existing FMC HDF5 file without modifying it."""
    with h5py.File(path, "r") as archive:
        case_id = str(archive.attrs["case_id"])
        if expected_case is not None and case_id != expected_case:
            raise ValueError(f"{path.name} contains case {case_id}, expected {expected_case}.")
        for required in ("fmc_raw", "time", "transducer_positions", "ground_truth"):
            if required not in archive:
                raise ValueError(f"{path.name} is missing the required {required!r} dataset.")
        raw = archive["fmc_raw"][:]
        residual = archive["fmc_residual"][:] if "fmc_residual" in archive else None
        time_s = np.asarray(archive["time"][:], dtype=np.float64)
        positions_m = np.asarray(archive["transducer_positions"][:], dtype=np.float64)
        ground_truth = archive["ground_truth"][:]
        cp_m_s = float(archive.attrs["cp"])
        cs_m_s = float(archive.attrs["cs"])
        dx_m = float(archive.attrs["dx"])
        dz_m = float(archive.attrs["dz"])
        dt_s = float(archive.attrs["dt"])
        configuration_data = archive["configuration_used"][()]
        if isinstance(configuration_data, bytes):
            configuration_data = configuration_data.decode("utf-8")
        configuration = yaml.safe_load(str(configuration_data))

    if raw.ndim != 3 or raw.shape[0] != raw.shape[1] or raw.shape[2] != time_s.size:
        raise ValueError(f"{path.name} has an inconsistent FMC shape or time vector.")
    if positions_m.shape != (raw.shape[0], 2):
        raise ValueError(f"{path.name} transducer positions do not match its FMC dimensions.")
    if ground_truth.ndim != 2 or not np.isin(ground_truth, (0, 1)).all():
        raise ValueError(f"{path.name} ground-truth mask must be a binary (z,x) array.")
    if residual is not None and residual.shape != raw.shape:
        raise ValueError(f"{path.name} residual FMC shape does not match fmc_raw.")
    arrays = (raw, time_s, positions_m)
    if residual is not None:
        arrays += (residual,)
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError(f"{path.name} contains non-finite FMC inputs.")
    if (
        time_s.size < 2
        or np.any(np.diff(time_s) <= 0)
        or not np.isclose(np.median(np.diff(time_s)), dt_s, rtol=1e-6, atol=1e-15)
        or min(cp_m_s, cs_m_s, dx_m, dz_m, dt_s) <= 0
    ):
        raise ValueError(f"{path.name} has invalid time sampling or physical metadata.")
    return FMCData(
        case_id=case_id,
        raw=raw,
        residual=residual,
        time_s=time_s,
        positions_m=positions_m,
        ground_truth=ground_truth,
        cp_m_s=cp_m_s,
        cs_m_s=cs_m_s,
        dx_m=dx_m,
        dz_m=dz_m,
        dt_s=dt_s,
        configuration=configuration,
    )


def interpolate_time(
    signal: NDArray[np.floating], time_s: FloatArray, query_s: NDArray[np.floating]
) -> FloatArray:
    """Vectorized linear interpolation with zero contribution outside the record."""
    values = np.asarray(signal)
    times = np.asarray(time_s, dtype=np.float64)
    query = np.asarray(query_s, dtype=np.float64)
    if values.ndim != 1 or times.ndim != 1 or values.size != times.size or times.size < 2:
        raise ValueError("A one-dimensional signal and matching time vector are required.")
    if not np.isfinite(values).all() or not np.isfinite(times).all() or not np.isfinite(query).all():
        raise ValueError("Signal, time, and query values must be finite.")
    if np.any(np.diff(times) <= 0):
        raise ValueError("Time samples must be strictly increasing.")
    valid = (query >= times[0]) & (query <= times[-1])
    right = np.searchsorted(times, query, side="right")
    left = np.clip(right - 1, 0, times.size - 2)
    right = left + 1
    fraction = (query - times[left]) / (times[right] - times[left])
    result = values[left] + fraction * (values[right] - values[left])
    return np.where(valid, result, 0.0).astype(np.float64, copy=False)


def travel_times(
    x_m: FloatArray,
    z_m: FloatArray,
    positions_m: FloatArray,
    cp_m_s: float,
) -> FloatArray:
    """Return P-P travel times with shape `(tx, rx, z, x)`."""
    x_grid, z_grid = np.meshgrid(
        np.asarray(x_m, dtype=np.float64), np.asarray(z_m, dtype=np.float64)
    )
    positions = np.asarray(positions_m, dtype=np.float64)
    if (
        x_grid.ndim != 2
        or positions.ndim != 2
        or positions.shape[1] != 2
        or not np.isfinite(positions).all()
        or not np.isfinite(cp_m_s)
        or cp_m_s <= 0
    ):
        raise ValueError("Grid, transducer positions, or P-wave speed is invalid.")
    one_way = np.sqrt(
        (x_grid[None, :, :] - positions[:, 0, None, None]) ** 2
        + (z_grid[None, :, :] - positions[:, 1, None, None]) ** 2
    )
    pair_times = one_way[:, None, :, :] + one_way[None, :, :, :]
    return pair_times / cp_m_s


def estimate_source_time_offset(
    control: FMCData,
    frequency_hz: float,
    source_t0_s: float,
    gate_half_width_s: float | None = None,
) -> tuple[float, dict[str, Any]]:
    """Calibrate effective pulse timing from off-diagonal direct paths in D00.

    The analytic-envelope peak is searched in a narrow gate around the predicted
    direct P arrival. No defect geometry is consulted.
    """
    if frequency_hz <= 0 or source_t0_s < 0:
        raise ValueError("Source frequency and center time are invalid.")
    gate = 0.5 / frequency_hz if gate_half_width_s is None else gate_half_width_s
    if not np.isfinite(gate) or gate <= 0:
        raise ValueError("Timing calibration gate must be finite and positive.")
    offsets: list[float] = []
    pairs: list[dict[str, float | int]] = []
    for tx in range(control.raw.shape[0]):
        for rx in range(control.raw.shape[1]):
            if tx == rx:
                continue
            distance = float(np.linalg.norm(control.positions_m[tx] - control.positions_m[rx]))
            travel_time = distance / control.cp_m_s
            predicted_peak = travel_time + source_t0_s
            in_gate = (control.time_s >= predicted_peak - gate) & (
                control.time_s <= predicted_peak + gate
            )
            indices = np.flatnonzero(in_gate)
            if indices.size == 0:
                continue
            envelope = np.abs(hilbert(control.raw[tx, rx].astype(np.float64)))
            peak_index = int(indices[np.argmax(envelope[indices])])
            measured_peak = float(control.time_s[peak_index])
            offset = measured_peak - travel_time
            offsets.append(offset)
            pairs.append(
                {
                    "tx": tx + 1,
                    "rx": rx + 1,
                    "distance_m": distance,
                    "geometric_travel_time_s": travel_time,
                    "envelope_peak_time_s": measured_peak,
                    "offset_s": offset,
                }
            )
    if not offsets:
        raise ValueError("D00 has no usable off-diagonal direct paths for timing calibration.")
    return float(np.median(offsets)), {
        "method": "median D00 off-diagonal analytic-envelope peak minus direct P-P travel time",
        "source_t0_s": source_t0_s,
        "sample_time_origin_s": float(control.time_s[0]),
        "velocity_sample_stagger_s": 0.5 * control.dt_s,
        "pairs_used": len(offsets),
        "pair_calibrations": pairs,
        "gate_half_width_s": gate,
        "defect_geometry_used": False,
    }


def reconstruct_tfm(
    fmc: NDArray[np.floating],
    time_s: FloatArray,
    positions_m: FloatArray,
    cp_m_s: float,
    x_m: FloatArray,
    z_m: FloatArray,
    source_time_offset_s: float,
) -> TFMResult:
    """Reconstruct signed and analytic coherent P-P TFM images on a `(z,x)` grid."""
    signals = np.asarray(fmc)
    positions = np.asarray(positions_m, dtype=np.float64)
    if (
        signals.ndim != 3
        or signals.shape[0] != signals.shape[1]
        or signals.shape[0] != positions.shape[0]
        or signals.shape[2] != np.asarray(time_s).size
        or not np.isfinite(signals).all()
        or not np.isfinite(source_time_offset_s)
    ):
        raise ValueError("FMC dimensions or source-time offset are invalid.")
    delays = travel_times(x_m, z_m, positions, cp_m_s) + source_time_offset_s
    expected_shape = (positions.shape[0], positions.shape[0], len(z_m), len(x_m))
    if delays.shape != expected_shape:
        raise ValueError("TFM travel-time table has an unexpected shape.")

    coherent_sum = np.zeros((len(z_m), len(x_m)), dtype=np.float64)
    analytic_sum = np.zeros_like(coherent_sum, dtype=np.complex128)
    for tx in range(signals.shape[0]):
        for rx in range(signals.shape[1]):
            trace = signals[tx, rx].astype(np.float64, copy=False)
            coherent_sum += interpolate_time(trace, time_s, delays[tx, rx])
            analytic_trace = hilbert(trace)
            analytic_sum += interpolate_time(
                analytic_trace.real, time_s, delays[tx, rx]
            ) + 1j * interpolate_time(analytic_trace.imag, time_s, delays[tx, rx])
    pair_count = signals.shape[0] * signals.shape[1]
    return TFMResult(
        coherent=coherent_sum / pair_count,
        envelope=np.abs(analytic_sum) / pair_count,
    )


def reconstruction_coordinates(
    domain: dict[str, Any], resolution_mm: float
) -> tuple[FloatArray, FloatArray, float, float]:
    """Create a cell-centered SI image grid with a configurable mm resolution."""
    if not np.isfinite(resolution_mm) or resolution_mm <= 0:
        raise ValueError("Reconstruction resolution must be finite and positive.")
    dx = resolution_mm * 1e-3
    dz = dx
    width = float(domain["width_mm"]) * 1e-3
    depth = float(domain["depth_mm"]) * 1e-3
    nx_float, nz_float = width / dx, depth / dz
    nx, nz = round(nx_float), round(nz_float)
    if not np.isclose(nx_float, nx) or not np.isclose(nz_float, nz):
        raise ValueError("Reconstruction spacing must divide the configured domain.")
    return (
        (np.arange(nx, dtype=np.float64) + 0.5) * dx,
        (np.arange(nz, dtype=np.float64) + 0.5) * dz,
        dx,
        dz,
    )


def make_reconstruction_roi(
    x_m: FloatArray, z_m: FloatArray, roi_config: dict[str, Any]
) -> BoolArray:
    """Build a defect-independent common image ROI from fixed physical margins."""
    x_min, x_max = float(roi_config["x_min_mm"]) * 1e-3, float(roi_config["x_max_mm"]) * 1e-3
    z_min, z_max = float(roi_config["z_min_mm"]) * 1e-3, float(roi_config["z_max_mm"]) * 1e-3
    if not (0 <= x_min < x_max <= x_m[-1] + (x_m[1] - x_m[0]) / 2):
        raise ValueError("Reconstruction x ROI must be ordered and within the domain.")
    if not (0 <= z_min < z_max <= z_m[-1] + (z_m[1] - z_m[0]) / 2):
        raise ValueError("Reconstruction z ROI must be ordered and within the domain.")
    xx, zz = np.meshgrid(x_m, z_m)
    roi = (xx >= x_min) & (xx <= x_max) & (zz >= z_min) & (zz <= z_max)
    if not roi.any():
        raise ValueError("Configured reconstruction ROI contains no image pixels.")
    return roi


def _common_input_metadata(data: dict[str, FMCData]) -> FMCData:
    reference = data["D00"]
    for case, item in data.items():
        if (
            item.raw.shape != reference.raw.shape
            or not np.array_equal(item.time_s, reference.time_s)
            or not np.allclose(item.positions_m, reference.positions_m, rtol=0, atol=1e-12)
            or not np.isclose(item.cp_m_s, reference.cp_m_s)
            or not np.isclose(item.dx_m, reference.dx_m)
            or not np.isclose(item.dz_m, reference.dz_m)
        ):
            raise ValueError(f"{case} FMC acquisition is not physically identical to D00.")
    return reference


def run_stage6(config_path: Path) -> dict[str, Any]:
    """Generate TFM reconstructions from existing FMC data only; never run FDTD."""
    config_path = config_path.resolve()
    root = config_path.parent
    config = load_config(config_path)
    dataset_root = root / str(config["output"]["dataset_root"])
    signal_root = dataset_root / "signals"
    reconstruction_root = dataset_root / "reconstructions"
    reconstruction_root.mkdir(parents=True, exist_ok=True)
    cases = [str(specimen["id"]) for specimen in config["specimens"]]
    if cases != ["D00", "D01", "D02", "D03"]:
        raise ValueError("Stage 6 expects the configured D00-D03 cases.")
    data = {
        case: load_fmc(signal_root / f"{case}_fmc.h5", case)
        for case in cases
    }
    reference = _common_input_metadata(data)
    x_m, z_m, dx_m, dz_m = reconstruction_coordinates(
        config["domain"], float(config["reconstruction"]["resolution_mm"])
    )
    if reference.ground_truth.shape != (z_m.size, x_m.size):
        raise ValueError("HDF5 ground truth and configured reconstruction grid differ.")
    roi = make_reconstruction_roi(x_m, z_m, config["reconstruction"]["roi"])
    source_configuration = reference.configuration["excitation"]
    frequency_hz = float(source_configuration["frequency_mhz"]) * 1e6
    source_t0_s = float(source_configuration["t0_cycles"]) / frequency_hz
    time_offset_s, timing_calibration = estimate_source_time_offset(
        reference, frequency_hz, source_t0_s
    )

    reconstructions: dict[str, dict[str, Any]] = {}
    common_reference = 0.0
    for case in cases:
        item = data[case]
        raw_result = reconstruct_tfm(
            item.raw,
            item.time_s,
            item.positions_m,
            item.cp_m_s,
            x_m,
            z_m,
            time_offset_s,
        )
        residual_result = None
        if case != "D00":
            if item.residual is None:
                raise ValueError(f"{case} is missing the expected control-subtracted FMC.")
            residual_result = reconstruct_tfm(
                item.residual,
                item.time_s,
                item.positions_m,
                item.cp_m_s,
                x_m,
                z_m,
                time_offset_s,
            )
        common_reference = max(
            common_reference,
            float(np.max(raw_result.envelope[roi])),
            0.0
            if residual_result is None
            else float(np.max(residual_result.envelope[roi])),
        )
        reconstructions[case] = {
            "raw": raw_result,
            "residual": residual_result,
            "input": item,
        }
    if not np.isfinite(common_reference) or common_reference <= 0:
        raise ValueError("All TFM images are zero; cannot define the common dB reference.")

    epsilon = float(config["reconstruction"]["db_epsilon"])
    dynamic_range_db = float(config["reconstruction"]["dynamic_range_db"])
    parameters = {
        "method": "coherent P-P Total Focusing Method",
        "raw_image_definition": "abs(coherent sum of analytic traces) / number of Tx-Rx pairs",
        "signed_image_dataset": "tfm_raw_coherent or tfm_residual_coherent",
        "travel_time": "(distance_tx + distance_rx) / cp + source_time_offset",
        "interpolation": "linear in the recorded time coordinate",
        "source_time_offset_s": time_offset_s,
        "source_time_offset_calibration": timing_calibration,
        "source_t0_s": source_t0_s,
        "sample_velocity_stagger_s": 0.5 * reference.dt_s,
        "velocity_model": "constant isotropic cp from D00 metadata",
        "resolution_m": {"dx": dx_m, "dz": dz_m},
        "roi_margins_mm": dict(config["reconstruction"]["roi"]),
        "roi_independent_of_ground_truth": True,
        "common_amplitude_reference_m_s": common_reference,
        "db_equation": "20*log10(max(image/common_reference, epsilon))",
        "db_epsilon": epsilon,
        "display_dynamic_range_db": dynamic_range_db,
        "fmc_pair_count": int(reference.raw.shape[0] ** 2),
        "input_transducer_count": int(reference.positions_m.shape[0]),
        "ground_truth_used_for_reconstruction": False,
    }
    output_paths: dict[str, str] = {}
    for case, results in reconstructions.items():
        item = results["input"]
        raw_result: TFMResult = results["raw"]
        residual_result: TFMResult | None = results["residual"]
        raw_db = 20.0 * np.log10(np.maximum(raw_result.envelope / common_reference, epsilon))
        target = reconstruction_root / f"{case}_tfm.h5"
        temporary = target.with_suffix(".tmp")
        with h5py.File(temporary, "w") as archive:
            archive.attrs["case_id"] = case
            archive.attrs["method"] = parameters["method"]
            archive.attrs["signal_units"] = "m/s"
            archive.attrs["coordinate_units"] = "m"
            archive.attrs["cp_m_s"] = item.cp_m_s
            archive.attrs["source_time_offset_s"] = time_offset_s
            archive.attrs["common_amplitude_reference_m_s"] = common_reference
            archive.create_dataset("tfm_raw", data=raw_result.envelope, compression="gzip")
            archive.create_dataset("tfm_raw_coherent", data=raw_result.coherent, compression="gzip")
            archive.create_dataset("tfm_raw_db", data=raw_db, compression="gzip")
            if residual_result is not None:
                residual_db = 20.0 * np.log10(
                    np.maximum(residual_result.envelope / common_reference, epsilon)
                )
                archive.create_dataset(
                    "tfm_residual", data=residual_result.envelope, compression="gzip"
                )
                archive.create_dataset(
                    "tfm_residual_coherent",
                    data=residual_result.coherent,
                    compression="gzip",
                )
                archive.create_dataset(
                    "tfm_residual_db", data=residual_db, compression="gzip"
                )
            archive.create_dataset("x_m", data=x_m)
            archive.create_dataset("z_m", data=z_m)
            archive.create_dataset("ground_truth", data=item.ground_truth, compression="gzip")
            archive.create_dataset("reconstruction_roi", data=roi.astype(np.uint8), compression="gzip")
            archive.create_dataset("transducer_positions", data=item.positions_m)
            archive.create_dataset("time", data=item.time_s)
            archive.create_dataset("cp", data=np.float64(item.cp_m_s))
            archive.create_dataset("cs", data=np.float64(item.cs_m_s))
            archive.create_dataset("dx", data=np.float64(item.dx_m))
            archive.create_dataset("dz", data=np.float64(item.dz_m))
            archive.create_dataset("dt", data=np.float64(item.dt_s))
            archive.create_dataset("frequency", data=np.float64(frequency_hz))
            archive.create_dataset("source_time_offset", data=np.float64(time_offset_s))
            archive.create_dataset(
                "source_fmc_path",
                data=(signal_root / f"{case}_fmc.h5").relative_to(root).as_posix(),
                dtype=h5py.string_dtype(encoding="utf-8"),
            )
            archive.create_dataset(
                "reconstruction_parameters",
                data=json.dumps(parameters, indent=2),
                dtype=h5py.string_dtype(encoding="utf-8"),
            )
            archive.create_dataset(
                "configuration_used",
                data=yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                dtype=h5py.string_dtype(encoding="utf-8"),
            )
        temporary.replace(target)
        output_paths[case] = target.relative_to(root).as_posix()

    summary = {
        "stage": 6,
        "data_source": "existing FMC HDF5 files; no FDTD or FMC acquisition executed",
        "cases": cases,
        "transducer_count": int(reference.positions_m.shape[0]),
        "fmc_shape": list(reference.raw.shape),
        "tfm_shape_zyx": [int(z_m.size), int(x_m.size)],
        "cp_m_s": reference.cp_m_s,
        "cs_m_s": reference.cs_m_s,
        "dt_s": reference.dt_s,
        "source_time_offset_s": time_offset_s,
        "common_amplitude_reference_m_s": common_reference,
        "roi_pixel_count": int(np.count_nonzero(roi)),
        "roi_area_mm2": float(np.count_nonzero(roi) * dx_m * dz_m * 1e6),
        "reconstruction_files": output_paths,
        "parameters": parameters,
        "limitations": [
            "The P-P travel-time model uses constant cp and does not model mode conversion.",
            "The effective timing offset is calibrated from D00 direct-path data.",
            "Four surface transducers provide limited aperture and spatial sampling.",
            "The residual image assumes a perfectly known healthy control.",
        ],
    }
    validation_root = root / str(config["output"]["validation_root"])
    validation_root.mkdir(parents=True, exist_ok=True)
    (validation_root / "reconstruction_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary
