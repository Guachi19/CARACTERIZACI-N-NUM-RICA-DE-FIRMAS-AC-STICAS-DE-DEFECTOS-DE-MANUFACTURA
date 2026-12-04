import csv

import numpy as np

from src.metrics import aggregate_acoustic_features, measure_tfm_image, segmentation_scores


def test_tfm_metrics_measure_localization_segmentation_and_contour_distance() -> None:
    x = (np.arange(7) + 0.5) * 1e-3
    z = (np.arange(7) + 0.5) * 1e-3
    ground_truth = np.zeros((7, 7), dtype=bool)
    ground_truth[3, 3] = True
    image = np.zeros((7, 7), dtype=np.float64)
    image[3, 3] = 1.0
    roi = np.ones_like(ground_truth)

    metrics = measure_tfm_image(
        image,
        ground_truth,
        roi,
        x,
        z,
        dx_m=1e-3,
        dz_m=1e-3,
        threshold_db=-6.0,
        specimen={"id": "D01", "defect_type": "pore"},
    )

    assert metrics["maximum_inside_ground_truth"] is True
    assert metrics["peak_to_centroid_distance_mm"] == 0.0
    assert metrics["peak_to_contour_distance_mm"] == 0.0
    assert metrics["iou"] == 1.0
    assert metrics["dice"] == 1.0
    assert metrics["segmentation_empty"] is False
    assert metrics["ground_truth_orientation_deg"] is None
    assert metrics["orientation_error_deg"] is None


def test_empty_thresholded_mask_has_undefined_overlap_metrics() -> None:
    truth = np.zeros((3, 3), dtype=bool)
    truth[1, 1] = True
    scores = segmentation_scores(truth, np.zeros_like(truth))

    assert scores == {"iou": None, "dice": None, "empty_prediction": True}

    metrics = measure_tfm_image(
        np.zeros((3, 3)),
        truth,
        np.ones_like(truth),
        np.array([0.5, 1.5, 2.5]) * 1e-3,
        np.array([0.5, 1.5, 2.5]) * 1e-3,
        dx_m=1e-3,
        dz_m=1e-3,
        threshold_db=-6.0,
        specimen={"id": "D01", "defect_type": "pore"},
    )
    assert metrics["segmentation_empty"] is True
    assert metrics["iou"] is None
    assert metrics["dice"] is None


def test_acoustic_summary_reuses_feature_csv_without_trace_normalization(tmp_path) -> None:
    path = tmp_path / "features.csv"
    columns = [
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
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerow(
            {
                "case_id": "D00",
                "tx": 1,
                "rx": 1,
                "amplitude_max_abs_m_s": 2.0,
                "rms_m_s": 1.0,
                "signal_energy_m2_s": 4.0,
                "dominant_frequency_hz": 2e6,
                "spectral_centroid_hz": 2.1e6,
                "arrival_time_s": 1e-6,
            }
        )
        writer.writerow(
            {
                "case_id": "D01",
                "tx": 1,
                "rx": 1,
                "amplitude_max_abs_m_s": 3.0,
                "rms_m_s": 1.5,
                "signal_energy_m2_s": 6.0,
                "dominant_frequency_hz": 1.9e6,
                "spectral_centroid_hz": 2e6,
                "arrival_time_s": 1.2e-6,
                "residual_amplitude_max_abs_m_s": 1.0,
                "residual_energy_m2_s": 8.0,
                "residual_energy_ratio": 2.0,
            }
        )

    summaries = {row["case_id"]: row for row in aggregate_acoustic_features(path)}

    assert summaries["D01"]["mean_peak_change_vs_D00_percent"] == 50.0
    assert summaries["D01"]["residual_to_control_energy_ratio"] == 2.0
    assert summaries["D00"]["residual_to_control_energy_ratio"] is None
