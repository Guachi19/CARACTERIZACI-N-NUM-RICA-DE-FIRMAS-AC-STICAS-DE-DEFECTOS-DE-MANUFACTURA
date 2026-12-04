"""Quantitative TFM, acoustic-feature, and robustness measurements."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_erosion, distance_transform_edt

from src.dataset import load_config
from src.geometry import defect_orientation_deg, make_grid
from src.reconstruction import (
    FMCData,
    load_fmc,
    make_reconstruction_roi,
    reconstruct_tfm,
)


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def _centroid(mask: BoolArray, x_m: FloatArray, z_m: FloatArray) -> tuple[float, float] | None:
    rows, columns = np.nonzero(mask)
    if rows.size == 0:
        return None
    return float(np.mean(x_m[columns])), float(np.mean(z_m[rows]))


def _boundary(mask: BoolArray) -> BoolArray:
    if not mask.any():
        return np.zeros_like(mask)
    return mask & ~binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)


def segmentation_scores(ground_truth: BoolArray, prediction: BoolArray) -> dict[str, Any]:
    """Return overlap scores; leave them undefined if either mask is empty."""
    truth = np.asarray(ground_truth, dtype=bool)
    predicted = np.asarray(prediction, dtype=bool)
    if truth.shape != predicted.shape:
        raise ValueError("Ground-truth and reconstructed masks must have equal shape.")
    if not truth.any() or not predicted.any():
        return {"iou": None, "dice": None, "empty_prediction": not predicted.any()}
    intersection = int(np.count_nonzero(truth & predicted))
    union = int(np.count_nonzero(truth | predicted))
    return {
        "iou": float(intersection / union),
        "dice": float(2 * intersection / (np.count_nonzero(truth) + np.count_nonzero(predicted))),
        "empty_prediction": False,
    }


def _orientation_difference(first: float, second: float) -> float:
    difference = abs(first - second) % 180.0
    return float(min(difference, 180.0 - difference))


def measure_tfm_image(
    image: FloatArray,
    ground_truth: BoolArray,
    roi: BoolArray,
    x_m: FloatArray,
    z_m: FloatArray,
    dx_m: float,
    dz_m: float,
    threshold_db: float,
    specimen: dict[str, Any],
) -> dict[str, Any]:
    """Measure peak localization, thresholded reflector geometry, and overlap."""
    values = np.asarray(image, dtype=np.float64)
    truth = np.asarray(ground_truth, dtype=bool) & roi
    if values.shape != roi.shape or truth.shape != roi.shape or values.shape != (z_m.size, x_m.size):
        raise ValueError("TFM image, ROI, mask, and coordinate dimensions must match.")
    if not np.isfinite(values).all() or not roi.any():
        raise ValueError("TFM image must be finite and ROI must be non-empty.")

    roi_values = values[roi]
    peak_amplitude = float(np.max(roi_values))
    peak_index = np.unravel_index(np.argmax(np.where(roi, values, -np.inf)), values.shape)
    peak_x_m, peak_z_m = float(x_m[peak_index[1]]), float(z_m[peak_index[0]])
    predicted = (
        (values >= peak_amplitude * 10.0 ** (threshold_db / 20.0)) & roi
        if peak_amplitude > 0
        else np.zeros_like(roi)
    )
    truth_centroid = _centroid(truth, x_m, z_m)
    segmentation_centroid = _centroid(predicted, x_m, z_m)
    truth_area_mm2 = float(np.count_nonzero(truth) * dx_m * dz_m * 1e6)
    pred_area_mm2 = float(np.count_nonzero(predicted) * dx_m * dz_m * 1e6)
    scores = segmentation_scores(truth, predicted)

    truth_boundary = _boundary(truth)
    predicted_boundary = _boundary(predicted)
    max_to_contour_mm: float | None = None
    boundary_distance_mm: float | None = None
    centroid_error_mm: float | None = None
    if truth_centroid is not None:
        centroid_error_mm = float(
            np.hypot(peak_x_m - truth_centroid[0], peak_z_m - truth_centroid[1]) * 1e3
        )
    if truth_boundary.any():
        distance_to_truth = distance_transform_edt(
            ~truth_boundary, sampling=(dz_m, dx_m)
        )
        max_to_contour_mm = float(distance_to_truth[peak_index] * 1e3)
        if predicted_boundary.any():
            distance_to_prediction = distance_transform_edt(
                ~predicted_boundary, sampling=(dz_m, dx_m)
            )
            symmetric_distance = 0.5 * (
                float(np.mean(distance_to_truth[predicted_boundary]))
                + float(np.mean(distance_to_prediction[truth_boundary]))
            )
            boundary_distance_mm = symmetric_distance * 1e3

    rows, columns = np.nonzero(predicted)
    extent_x_mm = float((columns.max() - columns.min() + 1) * dx_m * 1e3) if rows.size else None
    extent_z_mm = float((rows.max() - rows.min() + 1) * dz_m * 1e3) if rows.size else None
    grid = make_grid(
        {
            "width_mm": float(x_m.size * dx_m * 1e3),
            "depth_mm": float(z_m.size * dz_m * 1e3),
            "dx_mm": dx_m * 1e3,
            "dz_mm": dz_m * 1e3,
        }
    )
    orientation_is_meaningful = str(specimen.get("defect_type", "")).lower() in {
        "crack",
        "delamination",
    }
    reconstructed_orientation = (
        defect_orientation_deg(predicted, grid) if orientation_is_meaningful else None
    )
    true_orientation = defect_orientation_deg(truth, grid) if orientation_is_meaningful else None
    orientation_error: float | None = None
    if reconstructed_orientation is not None and true_orientation is not None:
        orientation_error = _orientation_difference(reconstructed_orientation, true_orientation)

    has_defect = bool(truth.any())
    return {
        "peak_amplitude_m_s": peak_amplitude,
        "maximum_x_mm": peak_x_m * 1e3,
        "maximum_z_mm": peak_z_m * 1e3,
        "maximum_inside_ground_truth": bool(truth[peak_index]) if has_defect else None,
        "ground_truth_centroid_x_mm": None if truth_centroid is None else truth_centroid[0] * 1e3,
        "ground_truth_centroid_z_mm": None if truth_centroid is None else truth_centroid[1] * 1e3,
        "peak_to_centroid_distance_mm": centroid_error_mm,
        "peak_to_contour_distance_mm": max_to_contour_mm,
        "ground_truth_area_mm2": truth_area_mm2,
        "segmentation_empty": not predicted.any(),
        "segmentation_area_mm2": pred_area_mm2,
        "segmentation_centroid_x_mm": (
            None if segmentation_centroid is None else segmentation_centroid[0] * 1e3
        ),
        "segmentation_centroid_z_mm": (
            None if segmentation_centroid is None else segmentation_centroid[1] * 1e3
        ),
        "segmentation_extent_x_mm": extent_x_mm,
        "segmentation_extent_z_mm": extent_z_mm,
        "ground_truth_orientation_deg": true_orientation,
        "segmentation_orientation_deg": reconstructed_orientation,
        "orientation_error_deg": orientation_error,
        "symmetric_mean_boundary_distance_mm": boundary_distance_mm,
        "false_positive_area_mm2": pred_area_mm2 if not has_defect else 0.0,
        **scores,
    }


def _read_features(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _number(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value in (None, ""):
        return None
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


def aggregate_acoustic_features(path: Path) -> list[dict[str, Any]]:
    """Aggregate saved per-pair features without reprocessing or normalizing traces."""
    rows = _read_features(path)
    cases = sorted({row["case_id"] for row in rows})
    grouped = {case: [row for row in rows if row["case_id"] == case] for case in cases}
    if "D00" not in grouped:
        raise ValueError("dataset/features.csv does not contain the D00 control.")
    control_energy = sum(_number(row, "signal_energy_m2_s") or 0.0 for row in grouped["D00"])
    control_peak_values = [
        _number(row, "amplitude_max_abs_m_s") for row in grouped["D00"]
    ]
    control_peak = float(np.mean([x for x in control_peak_values if x is not None]))

    summaries: list[dict[str, Any]] = []
    for case in cases:
        case_rows = grouped[case]

        def mean_feature(name: str) -> float | None:
            values = [_number(row, name) for row in case_rows]
            finite = [value for value in values if value is not None]
            return float(np.mean(finite)) if finite else None

        residual_energy = sum(
            _number(row, "residual_energy_m2_s") or 0.0 for row in case_rows
        )
        residual_peak = [
            _number(row, "residual_amplitude_max_abs_m_s") for row in case_rows
        ]
        raw_peak = mean_feature("amplitude_max_abs_m_s")
        summaries.append(
            {
                "case_id": case,
                "trace_count": len(case_rows),
                "mean_peak_amplitude_m_s": raw_peak,
                "mean_peak_change_vs_D00_percent": (
                    None
                    if raw_peak is None or control_peak == 0
                    else (raw_peak - control_peak) / control_peak * 100.0
                ),
                "mean_rms_m_s": mean_feature("rms_m_s"),
                "mean_signal_energy_m2_s": mean_feature("signal_energy_m2_s"),
                "sum_signal_energy_m2_s": sum(
                    _number(row, "signal_energy_m2_s") or 0.0 for row in case_rows
                ),
                "mean_dominant_frequency_hz": mean_feature("dominant_frequency_hz"),
                "mean_spectral_centroid_hz": mean_feature("spectral_centroid_hz"),
                "mean_arrival_time_s": mean_feature("arrival_time_s"),
                "mean_residual_peak_m_s": (
                    float(np.mean([x for x in residual_peak if x is not None]))
                    if any(x is not None for x in residual_peak)
                    else None
                ),
                "sum_residual_energy_m2_s": residual_energy if case != "D00" else None,
                "residual_to_control_energy_ratio": (
                    residual_energy / control_energy
                    if case != "D00" and control_energy > 0
                    else None
                ),
                "energy_measure_note": "integral(vz^2 dt), signal energy measure; not mechanical energy in joules",
            }
        )
    return summaries


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_stage7(config_path: Path) -> dict[str, Any]:
    """Evaluate existing TFM outputs and saved acoustic features; do not run FDTD."""
    config_path = config_path.resolve()
    root = config_path.parent
    config = load_config(config_path)
    dataset_root = root / str(config["output"]["dataset_root"])
    reconstruction_root = dataset_root / "reconstructions"
    validation_root = root / str(config["output"]["validation_root"])
    validation_root.mkdir(parents=True, exist_ok=True)
    specimens = {str(item["id"]): item for item in config["specimens"]}
    metrics_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    image_cache: dict[str, dict[str, Any]] = {}
    threshold_db_values = [float(value) for value in config["reconstruction"]["thresholds_db"]]
    primary_threshold_db = float(config["reconstruction"]["primary_threshold_db"])
    if primary_threshold_db not in threshold_db_values:
        threshold_db_values.append(primary_threshold_db)

    for case in ("D00", "D01", "D02", "D03"):
        reconstruction_path = reconstruction_root / f"{case}_tfm.h5"
        if not reconstruction_path.is_file():
            raise FileNotFoundError(f"Run stage 6 before stage 7; missing {reconstruction_path}.")
        with h5py.File(reconstruction_path, "r") as archive:
            x_m = archive["x_m"][:].astype(np.float64)
            z_m = archive["z_m"][:].astype(np.float64)
            image_roi = archive["reconstruction_roi"][:].astype(bool)
            ground_truth = archive["ground_truth"][:].astype(bool)
            dx_m = float(np.median(np.diff(x_m)))
            dz_m = float(np.median(np.diff(z_m)))
            image_cache[case] = {
                "x_m": x_m,
                "z_m": z_m,
                "roi": image_roi,
                "ground_truth": ground_truth,
                "dx_m": dx_m,
                "dz_m": dz_m,
                "raw": archive["tfm_raw"][:].astype(np.float64),
                "raw_db": archive["tfm_raw_db"][:].astype(np.float64),
                "residual": (
                    archive["tfm_residual"][:].astype(np.float64)
                    if "tfm_residual" in archive
                    else None
                ),
                "residual_db": (
                    archive["tfm_residual_db"][:].astype(np.float64)
                    if "tfm_residual_db" in archive
                    else None
                ),
                "positions_m": archive["transducer_positions"][:].astype(np.float64),
                "cp_m_s": float(archive["cp"][()]),
                "source_time_offset_s": float(archive["source_time_offset"][()]),
            }
        record = image_cache[case]
        for mode in ("raw", "residual"):
            image = record[mode]
            if image is None:
                continue
            for threshold_db in threshold_db_values:
                measured = measure_tfm_image(
                    image,
                    record["ground_truth"],
                    record["roi"],
                    record["x_m"],
                    record["z_m"],
                    record["dx_m"],
                    record["dz_m"],
                    threshold_db,
                    specimens[case],
                )
                threshold_rows.append(
                    {
                        "case_id": case,
                        "mode": mode,
                        "threshold_db": threshold_db,
                        **measured,
                    }
                )
                if threshold_db == primary_threshold_db:
                    metrics_rows.append(
                        {
                            "case_id": case,
                            "mode": mode,
                            "primary_threshold_db": primary_threshold_db,
                            **measured,
                        }
                    )

    _write_csv(validation_root / "reconstruction_metrics.csv", metrics_rows)
    _write_csv(validation_root / "threshold_sensitivity.csv", threshold_rows)
    acoustic_metrics = aggregate_acoustic_features(dataset_root / "features.csv")
    _write_csv(validation_root / "acoustic_metrics.csv", acoustic_metrics)
    robustness = _run_robustness(config, dataset_root, image_cache, specimens)
    if robustness:
        _write_csv(validation_root / "robustness.csv", robustness)

    summary = {
        "stage": 7,
        "metrics_source": "saved FMC features and stage-6 reconstructions",
        "control_case": "D00",
        "primary_threshold_db": primary_threshold_db,
        "thresholds_db": threshold_db_values,
        "reconstruction_metrics": metrics_rows,
        "threshold_sensitivity": threshold_rows,
        "acoustic_metrics": acoustic_metrics,
        "robustness": robustness,
        "limitations": [
            "D00 is the ideal control used for subtraction, not an independent reference-free validation.",
            "Overlap metrics are undefined when a thresholded segmentation is empty.",
            "Ground truth is used only after reconstruction for evaluation.",
            "Localization metrics quantify this synthetic test set and do not establish classifier performance.",
        ],
    }
    (validation_root / "quantitative_metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary


def _run_robustness(
    config: dict[str, Any],
    dataset_root: Path,
    image_cache: dict[str, dict[str, Any]],
    specimens: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reconstruct D01 after controlled signal noise and ±2% cp perturbations."""
    robustness_config = config["reconstruction"].get("robustness", {})
    if not bool(robustness_config.get("enabled", True)):
        return []
    reference = load_fmc(dataset_root / "signals" / "D01_fmc.h5", "D01")
    record = image_cache["D01"]
    x_m, z_m = record["x_m"], record["z_m"]
    roi, ground_truth = record["roi"], record["ground_truth"]
    specimen = specimens["D01"]
    source_offset = record["source_time_offset_s"]
    threshold_db = float(config["reconstruction"]["primary_threshold_db"])
    rows: list[dict[str, Any]] = []

    def add_result(label: str, fmc: NDArray[np.floating], cp_factor: float, snr_db: float | None) -> None:
        tfm = reconstruct_tfm(
            fmc,
            reference.time_s,
            reference.positions_m,
            reference.cp_m_s * cp_factor,
            x_m,
            z_m,
            source_offset,
        )
        measured = measure_tfm_image(
            tfm.envelope,
            ground_truth,
            roi,
            x_m,
            z_m,
            record["dx_m"],
            record["dz_m"],
            threshold_db,
            specimen,
        )
        rows.append(
            {
                "case_id": "D01",
                "scenario": label,
                "input_snr_db": snr_db,
                "cp_factor": cp_factor,
                "cp_used_m_s": reference.cp_m_s * cp_factor,
                **measured,
            }
        )

    add_result("baseline", reference.raw, 1.0, None)
    rng = np.random.default_rng(int(robustness_config.get("seed", 2027)))
    for snr_db in robustness_config.get("snr_db", [20, 10]):
        noisy = reference.raw.astype(np.float64)
        for tx in range(noisy.shape[0]):
            for rx in range(noisy.shape[1]):
                trace = noisy[tx, rx]
                noise_sigma = float(np.sqrt(np.mean(trace**2))) * 10.0 ** (-float(snr_db) / 20.0)
                noisy[tx, rx] += rng.normal(0.0, noise_sigma, size=trace.shape)
        add_result(f"white_noise_{float(snr_db):g}dB", noisy, 1.0, float(snr_db))
    for cp_factor in robustness_config.get("cp_factors", [0.98, 1.02]):
        add_result(f"cp_{float(cp_factor):.2f}", reference.raw, float(cp_factor), None)
    return rows
