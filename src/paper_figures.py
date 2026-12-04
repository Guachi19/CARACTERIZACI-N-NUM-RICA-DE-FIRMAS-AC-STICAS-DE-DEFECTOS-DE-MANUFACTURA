"""Publication-oriented figures and report for the existing FMC/TFM products."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from numpy.typing import NDArray
from src.dataset import load_config
from src.metrics import _write_csv
from src.reconstruction import FMCData, load_fmc


CASES = ("D00", "D01", "D02", "D03")
PAIR = (0, 3)
CASE_COLORS = {"D00": "#3b4cc0", "D01": "#1b9e77", "D02": "#d95f02", "D03": "#7570b3"}


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required prior-stage result is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _save_figure(fig: plt.Figure, figures_root: Path, stem: str) -> list[str]:
    paths: list[str] = []
    for extension in ("png", "svg", "pdf"):
        path = figures_root / f"{stem}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(path.as_posix())
    plt.close(fig)
    return paths


def _extent(x_m: NDArray[np.floating], z_m: NDArray[np.floating]) -> tuple[float, ...]:
    dx = float(np.median(np.diff(x_m)))
    dz = float(np.median(np.diff(z_m)))
    return (
        float((x_m[0] - dx / 2) * 1e3),
        float((x_m[-1] + dx / 2) * 1e3),
        float((z_m[-1] + dz / 2) * 1e3),
        float((z_m[0] - dz / 2) * 1e3),
    )


def _add_mask_contour(axis: plt.Axes, mask: NDArray[np.bool_], x_m: NDArray, z_m: NDArray,
                      color: str = "cyan", linewidth: float = 1.0, linestyle: str = "--") -> None:
    if mask.any():
        axis.contour(
            x_m * 1e3,
            z_m * 1e3,
            mask.astype(np.uint8),
            levels=[0.5],
            colors=[color],
            linewidths=[linewidth],
            linestyles=[linestyle],
        )


def _plot_tfm_pair(
    axis: plt.Axes,
    image_db: NDArray[np.floating],
    roi: NDArray[np.bool_],
    mask: NDArray[np.bool_],
    x_m: NDArray[np.floating],
    z_m: NDArray[np.floating],
    dynamic_range_db: float,
) -> Any:
    image = axis.imshow(
        image_db,
        origin="upper",
        extent=_extent(x_m, z_m),
        cmap="magma",
        vmin=-dynamic_range_db,
        vmax=0,
        interpolation="nearest",
        aspect="auto",
    )
    _add_mask_contour(axis, mask & roi, x_m, z_m)
    if roi.any():
        row, col = np.unravel_index(
            np.argmax(np.where(roi, image_db, -np.inf)), image_db.shape
        )
        axis.plot(x_m[col] * 1e3, z_m[row] * 1e3, marker="x", color="white", ms=5, mew=1.2)
    axis.set(xlabel="x (mm)", ylabel="z (mm)")
    return image


def _main_figure(
    figures_root: Path,
    fmc: dict[str, FMCData],
    recon: dict[str, dict[str, Any]],
    dynamic_range_db: float,
    roi_limits: dict[str, float],
) -> list[str]:
    fig, axes = plt.subplots(4, 4, figsize=(15, 11), constrained_layout=True)
    fig.suptitle("FMC sintético y reconstrucción TFM P–P", fontsize=15)
    maximum_signal = max(
        float(np.max(np.abs(fmc[case].raw[PAIR[0], PAIR[1]]))) for case in CASES
    )
    mesh = None
    for row, case in enumerate(CASES):
        data = fmc[case]
        result = recon[case]
        x_m, z_m = result["x_m"], result["z_m"]
        mask, roi = result["ground_truth"], result["roi"]
        ax = axes[row, 0]
        ax.imshow(mask, origin="upper", extent=_extent(x_m, z_m), cmap="gray_r", vmin=0, vmax=1)
        _add_mask_contour(ax, mask, x_m, z_m, color="red", linewidth=1.2, linestyle="-")
        ax.add_patch(
            Rectangle(
                (roi_limits["x_min_mm"], roi_limits["z_min_mm"]),
                roi_limits["x_max_mm"] - roi_limits["x_min_mm"],
                roi_limits["z_max_mm"] - roi_limits["z_min_mm"],
                fill=False,
                edgecolor="dodgerblue",
                linewidth=0.8,
                linestyle=":",
            )
        )
        ax.set(title=case, xlabel="x (mm)", ylabel="z (mm)")

        ax = axes[row, 1]
        ax.plot(data.time_s * 1e6, data.raw[PAIR[0], PAIR[1]], color=CASE_COLORS[case], lw=0.8)
        ax.set_ylim(-1.05 * maximum_signal, 1.05 * maximum_signal)
        ax.set(xlabel="Tiempo (µs)", ylabel="vz (m/s)")
        ax.grid(alpha=0.2)

        mesh = _plot_tfm_pair(
            axes[row, 2],
            result["raw_db"],
            roi,
            mask,
            x_m,
            z_m,
            dynamic_range_db,
        )
        if result["residual_db"] is None:
            axes[row, 3].set_facecolor("#eeeeee")
            axes[row, 3].text(0.5, 0.5, "No aplicable\n(control D00)", ha="center", va="center",
                              transform=axes[row, 3].transAxes)
            axes[row, 3].set(xlabel="x (mm)", ylabel="z (mm)")
            panel_extent = _extent(x_m, z_m)
            axes[row, 3].set_xlim(panel_extent[0], panel_extent[1])
            axes[row, 3].set_ylim(panel_extent[2], panel_extent[3])
        else:
            _plot_tfm_pair(
                axes[row, 3],
                result["residual_db"],
                roi,
                mask,
                x_m,
                z_m,
                dynamic_range_db,
            )
    axes[0, 0].set_title("Geometría (ROI azul)")
    axes[0, 1].set_title(f"A-scan raw, Tx{PAIR[0]+1}–Rx{PAIR[1]+1}")
    axes[0, 2].set_title("TFM raw (dB, referencia común)")
    axes[0, 3].set_title("TFM residual (dB, misma referencia)")
    if mesh is not None:
        fig.colorbar(
            mesh,
            ax=axes[:, 2:].ravel().tolist(),
            label="20 log10(I / Iref) (dB)",
            shrink=0.82,
        )
    return _save_figure(fig, figures_root, "paper_main_figure")


def _abstract_figure(
    figures_root: Path,
    fmc: dict[str, FMCData],
    recon: dict[str, dict[str, Any]],
    dynamic_range_db: float,
) -> list[str]:
    defects = ("D01", "D02", "D03")
    fig, axes = plt.subplots(3, 3, figsize=(11, 9), constrained_layout=True)
    fig.suptitle("Firmas residuales y TFM: resumen visual", fontsize=14)
    max_residual = max(
        float(np.max(np.abs(fmc[case].residual[PAIR[0], PAIR[1]])))
        for case in defects
        if fmc[case].residual is not None
    )
    mesh = None
    for row, case in enumerate(defects):
        data, result = fmc[case], recon[case]
        if data.residual is None or result["residual_db"] is None:
            raise ValueError(f"{case} requires residual FMC and TFM for the abstract figure.")
        x_m, z_m = result["x_m"], result["z_m"]
        axes[row, 0].imshow(
            result["ground_truth"],
            origin="upper",
            extent=_extent(x_m, z_m),
            cmap="gray_r",
            vmin=0,
            vmax=1,
        )
        _add_mask_contour(axes[row, 0], result["ground_truth"], x_m, z_m, color="red", linestyle="-")
        axes[row, 0].set(title=case, xlabel="x (mm)", ylabel="z (mm)")
        axes[row, 1].plot(
            data.time_s * 1e6,
            data.residual[PAIR[0], PAIR[1]],
            color=CASE_COLORS[case],
            lw=0.8,
        )
        axes[row, 1].set(
            xlabel="Tiempo (µs)", ylabel="Δvz (m/s)", ylim=(-1.05 * max_residual, 1.05 * max_residual)
        )
        axes[row, 1].grid(alpha=0.2)
        mesh = _plot_tfm_pair(
            axes[row, 2],
            result["residual_db"],
            result["roi"],
            result["ground_truth"],
            x_m,
            z_m,
            dynamic_range_db,
        )
    axes[0, 0].set_title("Ground truth")
    axes[0, 1].set_title(f"A-scan residual Tx{PAIR[0]+1}–Rx{PAIR[1]+1}")
    axes[0, 2].set_title("TFM residual, escala común")
    if mesh is not None:
        fig.colorbar(mesh, ax=axes[:, 2], label="Nivel relativo común (dB)", shrink=0.85)
    return _save_figure(fig, figures_root, "paper_abstract_figure")


def _comparison_figures(
    figures_root: Path,
    fmc: dict[str, FMCData],
    recon: dict[str, dict[str, Any]],
    metric_summary: dict[str, Any],
    dynamic_range_db: float,
) -> list[str]:
    paths: list[str] = []
    fig, axes = plt.subplots(4, 2, figsize=(10, 12), constrained_layout=True)
    image = None
    for row, case in enumerate(CASES):
        result = recon[case]
        for col, mode in enumerate(("raw", "residual")):
            ax = axes[row, col]
            image_db = result[f"{mode}_db"]
            if image_db is None:
                ax.set_facecolor("#eeeeee")
                ax.text(0.5, 0.5, "No aplicable (D00)", ha="center", va="center",
                        transform=ax.transAxes)
                ax.set_axis_off()
                continue
            image = ax.imshow(
                image_db,
                origin="upper",
                extent=_extent(result["x_m"], result["z_m"]),
                cmap="magma",
                vmin=-dynamic_range_db,
                vmax=0,
                interpolation="nearest",
            )
            _add_mask_contour(ax, result["ground_truth"], result["x_m"], result["z_m"])
            ax.set(title=case, xlabel="x (mm)", ylabel="z (mm)")
    axes[0, 0].set_title("TFM raw, referencia común")
    axes[0, 1].set_title("TFM residual, referencia común")
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), label="20 log10(I / Iref) (dB)")
    paths += _save_figure(fig, figures_root, "tfm_raw_vs_residual")

    defects = ("D01", "D02", "D03")
    rows = metric_summary["reconstruction_metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for mode, marker in (("raw", "o"), ("residual", "s")):
        selected = [row for row in rows if row["mode"] == mode and row["case_id"] in defects]
        by_case = {row["case_id"]: row for row in selected}
        axes[0].plot(
            defects,
            [by_case.get(case, {}).get("peak_to_centroid_distance_mm", np.nan) for case in defects],
            marker=marker,
            label=mode,
        )
        axes[1].plot(
            defects,
            [by_case.get(case, {}).get("peak_to_contour_distance_mm", np.nan) for case in defects],
            marker=marker,
            label=mode,
        )
    axes[0].set(title="Error de máximo a centroide", ylabel="Distancia (mm)", xlabel="Caso")
    axes[1].set(title="Máximo a contorno GT", ylabel="Distancia (mm)", xlabel="Caso")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    paths += _save_figure(fig, figures_root, "localization_errors")

    fig, axes = plt.subplots(3, 2, figsize=(10, 10), constrained_layout=True)
    for row, case in enumerate(defects):
        result = recon[case]
        truth = result["ground_truth"].astype(bool)
        for col, mode in enumerate(("raw", "residual")):
            ax = axes[row, col]
            values = result[mode]
            if values is None:
                ax.set_axis_off()
                continue
            peak = float(np.max(values[result["roi"]]))
            threshold = float(metric_summary["primary_threshold_db"])
            predicted = (
                (values >= peak * 10 ** (threshold / 20)) & result["roi"]
                if peak > 0
                else np.zeros_like(truth)
            )
            ax.imshow(values, origin="upper", extent=_extent(result["x_m"], result["z_m"]),
                      cmap="gray_r", interpolation="nearest")
            _add_mask_contour(ax, truth, result["x_m"], result["z_m"], color="lime",
                              linestyle="-", linewidth=1.2)
            _add_mask_contour(ax, predicted, result["x_m"], result["z_m"], color="red",
                              linestyle="--", linewidth=1.0)
            ax.set(title=f"{case}, {mode}: umbral {threshold:g} dB",
                   xlabel="x (mm)", ylabel="z (mm)")
    paths += _save_figure(fig, figures_root, "segmentation_comparison")

    threshold_rows = metric_summary["threshold_sensitivity"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for metric, axis in zip(("iou", "dice"), axes):
        for case in defects:
            for mode in ("raw", "residual"):
                selected = sorted(
                    (
                        row
                        for row in threshold_rows
                        if row["case_id"] == case and row["mode"] == mode and row[metric] is not None
                    ),
                    key=lambda row: row["threshold_db"],
                )
                if selected:
                    axis.plot(
                        [row["threshold_db"] for row in selected],
                        [row[metric] for row in selected],
                        marker="o",
                        color=CASE_COLORS[case],
                        linestyle="-" if mode == "raw" else "--",
                        label=f"{case} {mode}",
                    )
        axis.set(title=f"Sensibilidad del umbral: {metric.upper()}",
                 xlabel="Umbral relativo (dB)", ylabel=metric.upper(), ylim=(0, 1))
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, ncol=2)
    paths += _save_figure(fig, figures_root, "threshold_sensitivity")

    robustness = metric_summary.get("robustness", [])
    if robustness:
        labels = [row["scenario"] for row in robustness]
        errors = [row["peak_to_centroid_distance_mm"] for row in robustness]
        fig, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
        axis.bar(labels, errors, color="#4c78a8")
        axis.set(title="Sensibilidad de localización TFM en D01",
                 ylabel="Máximo a centroide GT (mm)", xlabel="Perturbación de entrada")
        axis.tick_params(axis="x", rotation=25)
        axis.grid(axis="y", alpha=0.25)
        paths += _save_figure(fig, figures_root, "robustness")

    # Signal and acquisition visualizations use unnormalized amplitudes.
    max_raw = max(float(np.max(np.abs(fmc[case].raw[PAIR[0], PAIR[1]]))) for case in CASES)
    fig, axis = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for case in CASES:
        axis.plot(
            fmc[case].time_s * 1e6,
            fmc[case].raw[PAIR[0], PAIR[1]],
            color=CASE_COLORS[case],
            lw=0.8,
            label=case,
        )
    axis.set(title=f"A-scan raw Tx{PAIR[0]+1}–Rx{PAIR[1]+1}",
             xlabel="Tiempo (µs)", ylabel="vz (m/s)", ylim=(-1.05 * max_raw, 1.05 * max_raw))
    axis.legend(ncol=4)
    axis.grid(alpha=0.2)
    paths += _save_figure(fig, figures_root, "ascan_comparison")

    defects_fmc = ("D01", "D02", "D03")
    max_res = max(
        float(np.max(np.abs(fmc[case].residual[PAIR[0], PAIR[1]])))
        for case in defects_fmc
        if fmc[case].residual is not None
    )
    fig, axis = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for case in defects_fmc:
        axis.plot(fmc[case].time_s * 1e6, fmc[case].residual[PAIR[0], PAIR[1]],
                  color=CASE_COLORS[case], lw=0.8, label=case)
    axis.set(title=f"A-scan residual Tx{PAIR[0]+1}–Rx{PAIR[1]+1}",
             xlabel="Tiempo (µs)", ylabel="Δvz (m/s)", ylim=(-1.05 * max_res, 1.05 * max_res))
    axis.legend(ncol=3)
    axis.grid(alpha=0.2)
    paths += _save_figure(fig, figures_root, "residual_signals")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for case in CASES:
        trace = fmc[case].raw[PAIR[0], PAIR[1]].astype(np.float64)
        dt_s = float(np.median(np.diff(fmc[case].time_s)))
        spectrum = np.abs(np.fft.rfft(trace)) * dt_s
        frequencies_mhz = np.fft.rfftfreq(trace.size, d=dt_s) / 1e6
        axes[0].plot(frequencies_mhz, spectrum, color=CASE_COLORS[case], lw=0.9, label=case)
    axes[0].set(xlim=(0, 10), xlabel="Frecuencia (MHz)", ylabel="|V(f)| (m)",
                title="Espectros A-scan raw")
    axes[0].legend(ncol=4, fontsize=8)
    axes[0].grid(alpha=0.2)
    acoustic_by_case = {row["case_id"]: row for row in metric_summary["acoustic_metrics"]}
    peak_values = [acoustic_by_case[case]["mean_peak_amplitude_m_s"] for case in CASES]
    ratio_values = [
        (
            acoustic_by_case[case]["residual_to_control_energy_ratio"]
            if acoustic_by_case[case]["residual_to_control_energy_ratio"] is not None
            else np.nan
        )
        for case in CASES
    ]
    axes[1].bar(np.arange(4) - 0.18, peak_values, width=0.36, label="Pico raw medio (m/s)")
    ax2 = axes[1].twinx()
    ax2.bar(np.arange(4) + 0.18, ratio_values, width=0.36, color="#f58518",
            label="E residual / control")
    axes[1].set_xticks(range(4), CASES)
    axes[1].set(title="Características acústicas", ylabel="Pico medio |vz| (m/s)")
    ax2.set_ylabel("E residual / E control (adimensional)")
    handles1, labels1 = axes[1].get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    axes[1].legend(handles1 + handles2, labels1 + labels2, fontsize=8)
    paths += _save_figure(fig, figures_root, "spectral_comparison")

    positions_x_mm = fmc["D00"].positions_m[:, 0] * 1e3
    global_bscan_max = max(float(np.max(np.abs(fmc[case].raw[PAIR[0]]))) for case in CASES)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), constrained_layout=True, sharey=True)
    image = None
    for axis, case in zip(axes, CASES):
        image = axis.imshow(
            fmc[case].raw[PAIR[0]],
            origin="upper",
            aspect="auto",
            extent=(fmc[case].time_s[0] * 1e6, fmc[case].time_s[-1] * 1e6,
                    positions_x_mm[-1], positions_x_mm[0]),
            cmap="seismic",
            vmin=-global_bscan_max,
            vmax=global_bscan_max,
        )
        axis.set(title=case, xlabel="Tiempo (µs)")
    axes[0].set_ylabel("Posición Rx (x, mm)")
    if image is not None:
        fig.colorbar(image, ax=axes, label="vz (m/s)", shrink=0.85)
    paths += _save_figure(fig, figures_root, "bscan_comparison")

    max_fmc = max(float(np.max(np.abs(fmc[case].raw))) for case in CASES)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), constrained_layout=True)
    image = None
    for axis, case in zip(axes, CASES):
        amplitudes = np.max(np.abs(fmc[case].raw), axis=2)
        image = axis.imshow(amplitudes, origin="upper", cmap="viridis", vmin=0, vmax=max_fmc)
        axis.set(title=case, xlabel="Rx")
        axis.set_xticks(range(len(fmc[case].positions_m)), range(1, len(fmc[case].positions_m) + 1))
        axis.set_yticks(range(len(fmc[case].positions_m)), range(1, len(fmc[case].positions_m) + 1))
    axes[0].set_ylabel("Tx")
    if image is not None:
        fig.colorbar(image, ax=axes, label="Máximo |vz| (m/s)", shrink=0.85)
    paths += _save_figure(fig, figures_root, "fmc_comparison")

    return paths


def _format(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/D"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}g}"
    return str(value)


def _write_paper_results(
    root: Path,
    config: dict[str, Any],
    stage6: dict[str, Any],
    metrics: dict[str, Any],
    figure_paths: list[str],
) -> dict[str, Any]:
    validation_path = root / str(config["output"]["validation_root"]) / "validation.json"
    validation = _read_json(validation_path)
    acoustic = {row["case_id"]: row for row in metrics["acoustic_metrics"]}
    localization = {
        (row["case_id"], row["mode"]): row for row in metrics["reconstruction_metrics"]
    }
    paper_rows: list[dict[str, Any]] = []
    for case in CASES:
        modes = ("raw",) if case == "D00" else ("raw", "residual")
        for mode in modes:
            acoustic_row = acoustic[case]
            localization_row = localization[(case, mode)]
            paper_rows.append(
                {
                    "case_id": case,
                    "mode": mode,
                    "raw_mean_peak_amplitude_m_s": acoustic_row["mean_peak_amplitude_m_s"],
                    "raw_mean_peak_change_vs_D00_percent": acoustic_row[
                        "mean_peak_change_vs_D00_percent"
                    ],
                    "raw_mean_signal_energy_m2_s": acoustic_row["mean_signal_energy_m2_s"],
                    "residual_mean_peak_amplitude_m_s": acoustic_row[
                        "mean_residual_peak_m_s"
                    ],
                    "residual_sum_energy_m2_s": acoustic_row["sum_residual_energy_m2_s"],
                    "residual_to_control_energy_ratio": acoustic_row[
                        "residual_to_control_energy_ratio"
                    ],
                    "maximum_x_mm": localization_row["maximum_x_mm"],
                    "maximum_z_mm": localization_row["maximum_z_mm"],
                    "peak_to_centroid_distance_mm": localization_row[
                        "peak_to_centroid_distance_mm"
                    ],
                    "peak_to_contour_distance_mm": localization_row[
                        "peak_to_contour_distance_mm"
                    ],
                    "segmentation_area_mm2": localization_row["segmentation_area_mm2"],
                    "iou": localization_row["iou"],
                    "dice": localization_row["dice"],
                    "orientation_error_deg": localization_row["orientation_error_deg"],
                    "symmetric_mean_boundary_distance_mm": localization_row[
                        "symmetric_mean_boundary_distance_mm"
                    ],
                    "threshold_db": metrics["primary_threshold_db"],
                }
            )
    results_dir = root / "results"
    _write_csv(results_dir / "paper_metrics.csv", paper_rows)

    numerical = validation.get("numerical_longitudinal", {})
    theoretical = validation.get("theoretical", {})
    cp_theory = theoretical.get("cp_m_s", stage6.get("cp_m_s"))
    cp_numeric = numerical.get("numerical_cp_m_s")
    cp_error = numerical.get("relative_error_percent")
    d01_residual = localization.get(("D01", "residual"), {})
    d03_residual = localization.get(("D03", "residual"), {})
    paragraphs = [
        (
            f"El conjunto contiene {len(CASES)} casos sintéticos y "
            f"{stage6['transducer_count'] ** 2 * len(CASES)} trazas FMC "
            f"({stage6['transducer_count']} × {stage6['transducer_count']} por caso), "
            f"sin repetir la propagación FDTD ni la adquisición. La validación longitudinal "
            f"previa informó cP teórica={_format(cp_theory, 7)} m/s, "
            f"cP numérica={_format(cp_numeric, 7)} m/s y error={_format(cp_error, 5)}%. "
            f"La calibración temporal TFM usa {stage6['parameters']['source_time_offset_calibration']['pairs_used']} "
            f"trayectorias directas no diagonales de D00; el offset efectivo estimado es "
            f"{stage6['source_time_offset_s'] * 1e6:.4f} µs. Las métricas acústicas se calcularon "
            f"con las señales y características guardadas, sin normalización individual de trazas."
        ),
        (
            f"Con el umbral primario de {metrics['primary_threshold_db']:g} dB, el máximo TFM residual "
            f"de D01 se localizó a {_format(d01_residual.get('peak_to_centroid_distance_mm'))} mm "
            f"del centroide geométrico; para D03 la distancia fue "
            f"{_format(d03_residual.get('peak_to_centroid_distance_mm'))} mm. Sus IoU fueron "
            f"{_format(d01_residual.get('iou'))} y {_format(d03_residual.get('iou'))}, respectivamente. "
            "Estos valores describen únicamente este modelo sintético y esta apertura de cuatro "
            "elementos; no constituyen una clasificación de defectos ni validación experimental. "
            "La diferencia residual requiere un control sano perfectamente conocido, mientras que "
            "la reconstrucción P–P de velocidad constante no modela conversión modal."
        ),
    ]
    report_lines = [
        "# Resultados preliminares de TFM y evaluación cuantitativa",
        "",
        "## A. Adquisición y procedencia",
        "",
        "Se procesaron los FMC HDF5 existentes de D00–D03. No se volvió a ejecutar FDTD ni FMC, "
        "y los archivos originales de señales no se modificaron.",
        "",
        "## B. Calibración temporal y ecuación TFM",
        "",
        "Para cada Tx/Rx y píxel `(x,z)`, el retardo P–P es "
        "`tau = (|r-r_tx| + |r-r_rx|)/cp + t_offset`. Se interpola linealmente en el tiempo "
        "muestreado. `tfm_*_coherent` almacena el promedio de la suma coherente real; "
        "`tfm_*` almacena la magnitud de la suma coherente de señales analíticas. Las imágenes "
        "dB usan `20 log10(max(I/Iref, epsilon))` con referencia común entre casos.",
        "",
        f"Offset calibrado D00: **{stage6['source_time_offset_s'] * 1e6:.6f} µs**, mediana de "
        f"{stage6['parameters']['source_time_offset_calibration']['pairs_used']} picos de envolvente "
        "analítica menos el tiempo geométrico P–P. La calibración no consulta la ground truth de defectos.",
        "",
        "## C. Región de interés y umbrales",
        "",
        (
            f"ROI física común: "
            f"x={stage6['parameters']['roi_margins_mm']['x_min_mm']:g}–"
            f"{stage6['parameters']['roi_margins_mm']['x_max_mm']:g} mm, "
            f"z={stage6['parameters']['roi_margins_mm']['z_min_mm']:g}–"
            f"{stage6['parameters']['roi_margins_mm']['z_max_mm']:g} mm. "
            "Umbral de segmentación primario: "
            f"{metrics['primary_threshold_db']} dB relativo al máximo de cada imagen; "
            f"sensibilidad adicional: {metrics['thresholds_db']} dB. El umbral es por imagen, "
            "por lo que las métricas de segmentación no comparan amplitudes absolutas."
        ),
        "",
        "## D. Localización",
        "",
        "`results/paper_metrics.csv` informa coordenadas del máximo, distancia al centroide y al contorno "
        "de ground truth. Para máscaras de segmentación incluye distancia media simétrica entre contornos.",
        "",
        "## E. Segmentación",
        "",
        "Se reportan área, IoU, Dice y dimensiones de la máscara umbralizada. Si la segmentación queda vacía, "
        "IoU/Dice se consignan como N/D en vez de asignar cero.",
        "",
        "## F. Orientación",
        "",
        "Para geometrías alargadas se estima orientación del eje principal mediante PCA; para el poro circular "
        "no se interpreta la orientación.",
        "",
        "## G. Robustez",
        "",
        "La sensibilidad usa solo FMC de D01: ruido blanco independiente por traza con SNR nominal de "
        "20 y 10 dB, y cp perturbada en ±2%. No se ejecutó solver en estas variantes.",
        "",
        "## H. Características acústicas",
        "",
        "`results/validation/acoustic_metrics.csv` reutiliza `dataset/features.csv`. "
        "La energía `integral(vz² dt)` es una medida de energía de señal (m²/s), no energía mecánica en joules. "
        "El cociente residual/control es una suma de energías de señal, no una probabilidad ni métrica de clase.",
        "",
        "## I. Figuras",
        "",
        *[f"- `{Path(path).relative_to(root).as_posix()}`" for path in figure_paths],
        "",
        "## J. Limitaciones",
        "",
        "- Las geometrías son idealizaciones sintéticas, con interfaz escalonada.",
        "- La TFM usa un modelo P–P homogéneo de velocidad constante; no incorpora S, conversión modal, anisotropía ni pérdidas calibradas.",
        "- Cuatro posiciones de superficie y su apertura limitada restringen resolución y cobertura.",
        "- Las imágenes residuales dependen de la sustracción respecto a D00, control ideal conocido.",
        "- No hay datos experimentales; las imágenes no prueban capacidad de clasificación.",
        "- No se implementó TFM full-wave, inversión, clasificación ni etapa 9.",
        "",
        "## K. Resumen cuantitativo",
        "",
        f"- Casos FMC procesados: {len(CASES)}.",
        f"- Trazas FMC existentes procesadas: {stage6['transducer_count'] ** 2 * len(CASES)}.",
        f"- cP teórica: {_format(cp_theory, 7)} m/s.",
        f"- cP numérica: {_format(cp_numeric, 7)} m/s.",
        f"- Error de cP previo: {_format(cp_error, 5)}%.",
        f"- Paso temporal FMC: {float(stage6['dt_s'])*1e9:.6f} ns.",
        "",
        "## L. Características por caso",
        "",
        "| Caso | Pico medio (m/s) | Cambio vs D00 (%) | RMS medio (m/s) | Energía residual/control |",
        "|---|---:|---:|---:|---:|",
    ]
    for case in CASES:
        row = acoustic[case]
        report_lines.append(
            f"| {case} | {_format(row['mean_peak_amplitude_m_s'])} | "
            f"{_format(row['mean_peak_change_vs_D00_percent'])} | "
            f"{_format(row['mean_rms_m_s'])} | {_format(row['residual_to_control_energy_ratio'])} |"
        )
    report_lines.extend(
        [
            "",
            "## M. Interpretación científica preliminar",
            "",
            paragraphs[0],
            "",
            paragraphs[1],
            "",
        ]
    )
    report_text = "\n".join(report_lines)
    (results_dir / "paper_results.md").write_text(report_text, encoding="utf-8")
    report_json = {
        "project": "XIII CIMM 2027",
        "stages": [6, 7, 8],
        "data_origin": "existing synthetic numerical FMC; no new simulation",
        "validation": validation,
        "stage6": stage6,
        "quantitative_metrics": metrics,
        "paper_table": paper_rows,
        "interpretation_paragraphs": paragraphs,
        "figures": [Path(path).relative_to(root).as_posix() for path in figure_paths],
        "limitations": [
            "No experimental validation.",
            "Two-dimensional isotropic homogeneous P-P delay model.",
            "Four-element limited aperture.",
            "Residuals require ideal D00 control acquisition.",
            "No classification or Stage 9.",
        ],
    }
    (results_dir / "paper_results.json").write_text(
        json.dumps(report_json, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report_json


def run_stage8(config_path: Path) -> dict[str, Any]:
    """Create publication figures and report from saved stage-5/6/7 artifacts."""
    config_path = config_path.resolve()
    root = config_path.parent
    config = load_config(config_path)
    dataset_root = root / str(config["output"]["dataset_root"])
    figures_root = root / str(config["output"]["figures_root"])
    figures_root.mkdir(parents=True, exist_ok=True)
    stage6 = _read_json(root / str(config["output"]["validation_root"]) / "reconstruction_summary.json")
    metrics = _read_json(root / str(config["output"]["validation_root"]) / "quantitative_metrics.json")
    fmc = {
        case: load_fmc(dataset_root / "signals" / f"{case}_fmc.h5", case)
        for case in CASES
    }
    recon: dict[str, dict[str, Any]] = {}
    for case in CASES:
        path = dataset_root / "reconstructions" / f"{case}_tfm.h5"
        if not path.is_file():
            raise FileNotFoundError(f"Run stage 6 before stage 8; missing {path}.")
        with h5py.File(path, "r") as archive:
            recon[case] = {
                "x_m": archive["x_m"][:],
                "z_m": archive["z_m"][:],
                "ground_truth": archive["ground_truth"][:].astype(bool),
                "roi": archive["reconstruction_roi"][:].astype(bool),
                "raw": archive["tfm_raw"][:],
                "raw_db": archive["tfm_raw_db"][:],
                "residual": archive["tfm_residual"][:] if "tfm_residual" in archive else None,
                "residual_db": (
                    archive["tfm_residual_db"][:] if "tfm_residual_db" in archive else None
                ),
            }
    dynamic_range_db = float(config["reconstruction"]["dynamic_range_db"])
    figure_paths: list[str] = []
    figure_paths.extend(
        _main_figure(
            figures_root,
            fmc,
            recon,
            dynamic_range_db,
            config["reconstruction"]["roi"],
        )
    )
    figure_paths.extend(_abstract_figure(figures_root, fmc, recon, dynamic_range_db))
    figure_paths.extend(
        _comparison_figures(figures_root, fmc, recon, metrics, dynamic_range_db)
    )
    report = _write_paper_results(root, config, stage6, metrics, figure_paths)
    return {
        "stage": 8,
        "figure_files": figure_paths,
        "paper_results_json": "results/paper_results.json",
        "paper_results_markdown": "results/paper_results.md",
        "paper_metrics_csv": "results/paper_metrics.csv",
        "figure_count": len({Path(path).stem for path in figure_paths}),
        "cases": list(CASES),
        "summary_created": bool(report),
    }
