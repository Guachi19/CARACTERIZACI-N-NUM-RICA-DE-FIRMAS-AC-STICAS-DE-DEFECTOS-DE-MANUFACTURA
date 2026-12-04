"""Scientific visualizations for geometry and elastic-property maps."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.animation import FuncAnimation, PillowWriter
from numpy.typing import NDArray

from src.geometry import Grid
from src.materials import IsotropicMaterial

if TYPE_CHECKING:
    from src.fdtd import SimulationResult


UNITS = {
    "rho": r"kg m$^{-3}$",
    "E": "Pa",
    "lambda": "Pa",
    "mu": "Pa",
    "cp": r"m s$^{-1}$",
    "cs": r"m s$^{-1}$",
}

TITLES = {
    "rho": "Density",
    "E": "Young's modulus",
    "lambda": "Lamé parameter λ",
    "mu": "Lamé parameter μ",
    "cp": "Compressional speed",
    "cs": "Shear speed",
}


def _save_both(fig: plt.Figure, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_geometry_comparison(
    masks: Mapping[str, NDArray[np.bool_]], grid: Grid, output_base: Path
) -> None:
    """Plot all specimen masks with common axes and a categorical color scale."""
    ids = list(masks)
    fig, axes = plt.subplots(1, len(ids), figsize=(4.0 * len(ids), 4.0), constrained_layout=True)
    image = None
    for axis, specimen_id in zip(np.atleast_1d(axes), ids):
        image = axis.imshow(
            masks[specimen_id].astype(np.uint8),
            origin="upper",
            extent=(0, grid.width * 1e3, grid.depth * 1e3, 0),
            interpolation="nearest",
            cmap=ListedColormap(["#d9e6f2", "#b21f35"]),
            vmin=0,
            vmax=1,
        )
        axis.set(title=specimen_id, xlabel="x (mm)", ylabel="z (mm)")
        axis.set_aspect("equal")
    assert image is not None
    colorbar = fig.colorbar(image, ax=np.atleast_1d(axes).tolist(), ticks=(0, 1), shrink=0.82)
    colorbar.ax.set_yticklabels(["Solid", "Discontinuity"])
    colorbar.set_label("Binary ground truth (dimensionless)")
    _save_both(fig, output_base)


def plot_material_maps(
    specimen_id: str,
    defect_mask: NDArray[np.bool_],
    maps: Mapping[str, NDArray[np.float64]],
    grid: Grid,
    material: IsotropicMaterial,
    output_base: Path,
) -> None:
    """Plot all six properties using shared, material-derived limits."""
    limits = {
        "rho": (material.rho * 0.95, material.rho * 1.05),
        "E": (material.youngs_modulus * 0.95, material.youngs_modulus * 1.05),
        "lambda": (material.lambda_lame * 0.95, material.lambda_lame * 1.05),
        "mu": (material.mu * 0.95, material.mu * 1.05),
        "cp": (material.cp * 0.95, material.cp * 1.05),
        "cs": (material.cs * 0.95, material.cs * 1.05),
    }
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    extent = (0, grid.width * 1e3, grid.depth * 1e3, 0)
    for axis, name in zip(axes.flat, maps):
        cmap = plt.get_cmap("viridis").with_extremes(bad="#272727")
        image = axis.imshow(
            np.ma.masked_invalid(maps[name]),
            origin="upper",
            extent=extent,
            interpolation="nearest",
            cmap=cmap,
            vmin=limits[name][0],
            vmax=limits[name][1],
        )
        axis.set(title=TITLES[name], xlabel="x (mm)", ylabel="z (mm)")
        axis.set_aspect("equal")
        colorbar = fig.colorbar(image, ax=axis, shrink=0.86)
        colorbar.set_label(UNITS[name])
    fig.suptitle(f"{specimen_id}: solid-only elastic property maps")
    _save_both(fig, output_base)


def plot_simulation_results(
    case: str,
    result: SimulationResult,
    grid: Grid,
    figures_root: Path,
    animations_root: Path,
    make_animation: bool = False,
    defect_mask: NDArray[np.bool_] | None = None,
) -> list[Path]:
    """Write pulse, final wavefields, receiver, snapshot, energy, and optional GIF plots."""
    figures_root.mkdir(parents=True, exist_ok=True)
    extent = (0, grid.width * 1e3, grid.depth * 1e3, 0)
    x_mm, z_mm = grid.x * 1e3, grid.z * 1e3
    files: list[Path] = []

    fig, axis = plt.subplots(figsize=(8, 4))
    axis.plot(result.excitation_times_s * 1e6, result.excitation_wavelet, color="#234f81")
    axis.set(
        title="Dimensionless Ricker excitation",
        xlabel="Time (µs)",
        ylabel="Amplitude",
        xlim=(0, result.excitation_times_s[-1] * 1e6),
    )
    axis.grid(True, alpha=0.25)
    base = figures_root / f"{case}_excitation"
    _save_both(fig, base)
    files.extend((base.with_suffix(".png"), base.with_suffix(".svg")))

    vx_center = 0.5 * (result.vx[:, :-1] + result.vx[:, 1:])
    vz_center = 0.5 * (result.vz[:-1, :] + result.vz[1:, :])
    fields = (
        ("vx", vx_center, "Velocity vx (m/s)", "RdBu_r", True),
        ("vz", vz_center, "Velocity vz (m/s)", "RdBu_r", True),
        ("speed", np.hypot(vx_center, vz_center), "Velocity magnitude (m/s)", "viridis", False),
    )
    for name, field, title, cmap_name, diverging in fields:
        displayed = np.asarray(field, dtype=np.float64).copy()
        if defect_mask is not None:
            displayed[defect_mask] = np.nan
        cmap = plt.get_cmap(cmap_name).with_extremes(bad="#272727")
        limit = float(np.nanmax(np.abs(displayed))) if diverging else float(np.nanmax(displayed))
        limit = max(limit, np.finfo(np.float32).tiny)
        fig, axis = plt.subplots(figsize=(8, 5))
        image = axis.imshow(
            np.ma.masked_invalid(displayed),
            origin="upper",
            extent=extent,
            interpolation="nearest",
            cmap=cmap,
            vmin=-limit if diverging else 0,
            vmax=limit,
        )
        if defect_mask is not None and defect_mask.any():
            axis.contour(x_mm, z_mm, defect_mask.astype(float), levels=(0.5,), colors="black")
        axis.set(title=f"{case}: {title}", xlabel="x (mm)", ylabel="z (mm)")
        axis.set_aspect("equal")
        fig.colorbar(image, ax=axis, label="m/s")
        base = figures_root / f"{case}_{name}"
        _save_both(fig, base)
        files.extend((base.with_suffix(".png"), base.with_suffix(".svg")))

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    time_us = result.receiver_times_s * 1e6
    for receiver_index, (x, z) in enumerate(zip(result.receiver_x_m, result.receiver_z_m)):
        label = f"R{receiver_index + 1} ({x * 1e3:.2f}, {z * 1e3:.2f}) mm"
        axes[0].plot(time_us, result.receiver_vx[:, receiver_index], label=label)
        axes[1].plot(time_us, result.receiver_vz[:, receiver_index], label=label)
    axes[0].set_ylabel("vx (m/s)")
    axes[1].set_ylabel("vz (m/s)")
    axes[1].set_xlabel("Time (µs)")
    axes[0].set_title(f"{case}: diagnostic receiver traces")
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend()
    base = figures_root / f"{case}_receivers"
    _save_both(fig, base)
    files.extend((base.with_suffix(".png"), base.with_suffix(".svg")))

    selected = np.unique(
        np.linspace(
            0, result.snapshot_magnitude.shape[0] - 1,
            min(4, result.snapshot_magnitude.shape[0]),
            dtype=int,
        )
    )
    snapshot_limit = max(float(np.max(result.snapshot_magnitude)), np.finfo(np.float32).tiny)
    fig, axes = plt.subplots(1, selected.size, figsize=(4.2 * selected.size, 4), constrained_layout=True)
    axes_array = np.atleast_1d(axes)
    image = None
    for axis, snapshot_index in zip(axes_array, selected):
        image = axis.imshow(
            result.snapshot_magnitude[snapshot_index],
            origin="upper",
            extent=extent,
            interpolation="nearest",
            cmap="viridis",
            vmin=0,
            vmax=snapshot_limit,
        )
        if defect_mask is not None and defect_mask.any():
            axis.contour(x_mm, z_mm, defect_mask.astype(float), levels=(0.5,), colors="white")
        axis.set(
            title=f"t = {result.snapshot_times_s[snapshot_index] * 1e6:.2f} µs",
            xlabel="x (mm)",
            ylabel="z (mm)",
        )
        axis.set_aspect("equal")
    assert image is not None
    fig.colorbar(image, ax=axes_array.tolist(), label="Velocity magnitude (m/s)", shrink=0.85)
    fig.suptitle(f"{case}: wavefield snapshots (common scale)")
    base = figures_root / f"{case}_snapshots"
    _save_both(fig, base)
    files.extend((base.with_suffix(".png"), base.with_suffix(".svg")))

    fig, axis = plt.subplots(figsize=(8, 4))
    maximum_energy = float(np.max(result.energy_j_per_m))
    positive_energy = result.energy_j_per_m > maximum_energy * 1e-10
    if positive_energy.any():
        axis.semilogy(
            result.energy_times_s[positive_energy] * 1e6,
            result.energy_j_per_m[positive_energy],
            color="#9b3a31",
        )
    else:
        axis.text(0.5, 0.5, "No positive energy", ha="center", va="center", transform=axis.transAxes)
    axis.set(
        title=f"{case}: plane-strain mechanical energy",
        xlabel="Time (µs)",
        ylabel="Energy per unit thickness (J/m)",
    )
    axis.grid(True, which="both", alpha=0.25)
    base = figures_root / f"{case}_energy"
    _save_both(fig, base)
    files.extend((base.with_suffix(".png"), base.with_suffix(".svg")))

    if make_animation:
        animations_root.mkdir(parents=True, exist_ok=True)
        fig, axis = plt.subplots(figsize=(8, 5))
        image = axis.imshow(
            result.snapshot_magnitude[0],
            origin="upper",
            extent=extent,
            interpolation="nearest",
            cmap="viridis",
            vmin=0,
            vmax=snapshot_limit,
        )
        if defect_mask is not None and defect_mask.any():
            axis.contour(x_mm, z_mm, defect_mask.astype(float), levels=(0.5,), colors="white")
        axis.set(xlabel="x (mm)", ylabel="z (mm)")
        axis.set_aspect("equal")
        fig.colorbar(image, ax=axis, label="Velocity magnitude (m/s)")

        def update(frame: int) -> tuple[Any, ...]:
            image.set_data(result.snapshot_magnitude[frame])
            axis.set_title(f"{case}: t = {result.snapshot_times_s[frame] * 1e6:.2f} µs")
            return (image,)

        animation = FuncAnimation(
            fig, update, frames=result.snapshot_magnitude.shape[0], blit=False
        )
        animation_path = animations_root / f"{case}_propagation.gif"
        animation.save(animation_path, writer=PillowWriter(fps=10))
        plt.close(fig)
        files.append(animation_path)
    return files
