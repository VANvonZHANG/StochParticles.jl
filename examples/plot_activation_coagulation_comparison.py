#!/usr/bin/env python3
"""Generate activation-only vs activation-with-coagulation comparison plots."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize

from analysis.activation_analysis import size_resolved_activation
from analysis.coagulation_analysis import dataset_series
from analysis.figure_style import (
    PALETTE,
    add_panel_label,
    apply_publication_style,
    draw_replicates_with_mean,
    finish_panel,
    save_png,
)
from analysis.smoothing import dense_log_grid
from analysis.stochparticles_io import DATA_DIR, FIG_DIR, read_scene


SCENE_NAME = "activation_coagulation_comparison"
DATA_PATH = DATA_DIR / f"{SCENE_NAME}.h5"
COMPOSITE_PATH = FIG_DIR / f"{SCENE_NAME}.png"
PANEL_DIR = FIG_DIR / SCENE_NAME

PANEL_PATHS = {
    "a": PANEL_DIR / "a_mode_number.png",
    "b": PANEL_DIR / "b_mean_wet_diameter.png",
    "c": PANEL_DIR / "c_kernel_attribution_aitken.png",
    "d": PANEL_DIR / "d_kernel_attribution_droplet.png",
    "e": PANEL_DIR / "e_kernel_attribution_cross.png",
    "f": PANEL_DIR / "f_size_resolved_activation.png",
    "g": PANEL_DIR / "g_with_coagulation_heatmap.png",
    "h": PANEL_DIR / "h_activation_only_heatmap.png",
}

CASE_LABELS = {
    "activation_only": "Activation only",
    "activation_with_coagulation": "With coagulation",
}

CASE_COLORS = {
    "activation_only": PALETTE["activation_only"],
    "activation_with_coagulation": PALETTE["activation_with_coagulation"],
}

MODE_LABELS = {"aitken": "Small–small", "droplet": "Large–large", "cross": "Small–large"}
MODE_COLORS = {"aitken": PALETTE["aerosol"], "droplet": PALETTE["cloud"]}
MODE_SERIES = {
    "aitken": "number_concentration_aitken",
    "droplet": "number_concentration_droplet",
}


ATTRIBUTION_COMPONENTS = (
    ("brownian", "Brownian", PALETTE["brownian"]),
    ("gravity_still", "Still-air gravity", PALETTE["gravitational"]),
    ("turbulence_increment", "Turbulence increment", PALETTE["turbulent"]),
)

KDE_DENSITY_LABEL = "KDE number density (m$^{-3}$ dex$^{-1}$)"
KDE_BANDWIDTH_DEX = 0.06


def _ensemble_spectrum(reps, grid):
    """Average dN/dlog10(D) on the saved time grid, using a common log-diameter bandwidth."""
    time = reps[0].arrays["time"]
    log_grid = np.log10(grid)
    spectrum = np.zeros((time.size, grid.size))
    for rep in reps:
        if not np.array_equal(rep.arrays["time"], time):
            raise ValueError("Ensemble spectra require a common save grid")
        # Distribute the particles' concentrations to adjacent log-diameter grid points.
        samples = rep.arrays["diameter_samples"]
        rows, cols = np.nonzero(np.isfinite(samples) & (samples > 0))
        x = np.interp(np.log10(samples[rows, cols]), log_grid, np.arange(grid.size))
        left = np.minimum(x.astype(int), grid.size - 2)
        fraction = x - left
        weights = 1.0 / (len(reps) * rep.arrays["volume"][rows])
        np.add.at(spectrum, (rows, left), weights * (1 - fraction))
        np.add.at(spectrum, (rows, left + 1), weights * fraction)
    z = (log_grid[:, None] - log_grid[None, :]) / KDE_BANDWIDTH_DEX
    gaussian = np.exp(-0.5 * z**2) / (np.sqrt(2 * np.pi) * KDE_BANDWIDTH_DEX)
    return time, grid, spectrum @ gaussian


def _full_time_axis(ax, time):
    # Resolve the first minute while retaining the full ten-minute growth history.
    ax.set_xscale("symlog", linthresh=60, linscale=0.9)
    ticks = [t for t in (0, 15, 30, 45, 60, 120, 300, 600) if t <= time[-1]]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(time[0], time[-1])
    ax.set_xlabel("Time (s)")


def _style_time_axis(ax, ylabel):
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#d9d9d9", lw=0.45, alpha=0.7)


def _kde_norm_from_reference(volume: float, *heatmaps: np.ndarray) -> LogNorm:
    # One simulated particle per cubic domain per dex sets the visible density floor.
    floor = 1.0 / volume
    peak = max(float(np.nanmax(heatmap)) for heatmap in heatmaps)
    return LogNorm(vmin=floor, vmax=max(peak, floor * 1.01), clip=True)


def _plot_heatmap(
    ax,
    time: np.ndarray,
    diameter_grid: np.ndarray,
    heatmap: np.ndarray,
    norm: Normalize,
):
    cmap = plt.get_cmap("cividis").copy()
    cmap.set_bad(cmap(0.0))
    mesh = ax.pcolormesh(
        time,
        diameter_grid * 1e6,
        np.ma.masked_invalid(np.asarray(heatmap, dtype=float).T),
        shading="gouraud",
        cmap=cmap,
        norm=norm,
    )
    ax.set_yscale("log")
    _full_time_axis(ax, time)
    ax.set_ylabel(r"Wet diameter ($\mu$m)")
    ax.grid(False)
    return mesh


def prepare_scene():
    scene = read_scene(DATA_PATH)
    try:
        only_reps = scene["activation_only"]
        coag_reps = scene["activation_with_coagulation"]
    except KeyError as exc:
        available = ", ".join(sorted(scene))
        raise KeyError(f"required case missing from {DATA_PATH}; available cases: {available}") from exc

    edges = only_reps[0].arrays["bin_edges"]
    wet_grid = dense_log_grid(edges[0], edges[-1], n=461)
    dry_samples = np.concatenate([rep.arrays["dry_diameter_samples"][-1] for rep in only_reps])
    dry_samples = dry_samples[np.isfinite(dry_samples) & (dry_samples > 0)]
    dry_edges = np.geomspace(dry_samples.min(), dry_samples.max(), num=44)
    only_spectrum = _ensemble_spectrum(only_reps, wet_grid)
    coag_spectrum = _ensemble_spectrum(coag_reps, wet_grid)
    heatmap_norm = _kde_norm_from_reference(
        float(only_reps[0].attrs["volume"]), only_spectrum[2], coag_spectrum[2]
    )

    activation_radius = float(
        only_reps[0].attrs.get("activation_radius", coag_reps[0].attrs.get("activation_radius", 0.0))
    )

    return {
        "activation_only": only_reps,
        "activation_with_coagulation": coag_reps,
        "dry_edges": dry_edges,
        "heatmaps": {
            "activation_only": only_spectrum,
            "activation_with_coagulation": coag_spectrum,
        },
        "heatmap_norm": heatmap_norm,
        "activation_radius": activation_radius,
    }


def plot_mode_number(ax, data) -> None:
    coag = data["activation_with_coagulation"]
    threshold_nm = coag[0].attrs["mode_dry_diameter_threshold"] * 1e9
    for mode, series in MODE_SERIES.items():
        time, rows = dataset_series(coag, series)
        comparison = "<" if mode == "aitken" else r"\geq"
        label = rf"Dry $D {comparison} {threshold_nm:g}$ nm"
        draw_replicates_with_mean(ax, time, rows / rows[:, :1], MODE_COLORS[mode], label)
    # Each dry-size class keeps its initial count under condensation alone.
    control_time, control = dataset_series(data["activation_only"], "number_concentration")
    ax.plot(control_time, np.mean(control / control[:, :1], axis=0),
            color="0.3", lw=1.3, ls="--", label="Activation only")
    _style_time_axis(ax, r"$N / N_0$")
    ax.set_xlim(0, min(60, time[-1]))
    ax.set_ylim(-0.025, 1.065)
    ax.legend(loc="lower left", fontsize=6)


def plot_mean_wet_diameter(ax, data) -> None:
    for case in CASE_LABELS:
        time, rows = dataset_series(data[case], "mean_diameter")
        draw_replicates_with_mean(ax, time, rows * 1e6, CASE_COLORS[case], CASE_LABELS[case])
    ax.set_yscale("log")
    _style_time_axis(ax, r"Mean wet diameter ($\mu$m)")
    _full_time_axis(ax, time)
    ax.legend(loc="lower right", fontsize=6)


def plot_kernel_attribution(ax, data, mode_class: str, *, legend=True) -> None:
    reps = data["activation_with_coagulation"]
    time, totals = dataset_series(reps, f"rate_total_{mode_class}")
    allowed = totals > 0
    counts = allowed.sum(axis=0)
    positive = np.zeros_like(time, dtype=float)
    negative = np.zeros_like(positive)
    for field, label, color in ATTRIBUTION_COMPONENTS:
        _, rates = dataset_series(reps, f"rate_{field}_{mode_class}")
        fractions = np.divide(rates, totals, where=allowed, out=np.zeros_like(totals))
        mean = np.divide(fractions.sum(axis=0), counts, where=counts > 0,
                         out=np.full(time.shape, np.nan))
        top = positive + np.maximum(mean, 0)
        bottom = negative + np.minimum(mean, 0)
        ax.fill_between(time, positive, top, color=color, label=label, alpha=0.85, lw=0)
        if np.any(mean < 0):
            ax.fill_between(time, bottom, negative, color=color, alpha=0.85, lw=0)
        positive, negative = top, bottom
    valid = counts > 0
    _style_time_axis(ax, "Fraction of class rate")
    ax.set_title(f"{MODE_LABELS[mode_class]} pairs")
    _, all_rates = dataset_series(reps, "rate_total")
    active_times = time[np.any(all_rates > 0, axis=0)]
    if active_times.size:
        ax.set_xlim(0, max(float(active_times[-1]), 1.0))
    if np.any(valid):
        ax.set_ylim(min(0, negative[valid].min()), max(1, positive[valid].max()))
    if legend:
        ax.legend(loc="center", fontsize=6, frameon=True, framealpha=0.93, edgecolor="none")


def plot_activation_only_heatmap(ax, fig, data, *, colorbar: bool = True):
    time, grid, heatmap = data["heatmaps"]["activation_only"]
    mesh = _plot_heatmap(ax, time, grid, heatmap, data["heatmap_norm"])
    ax.set_title("Activation only", pad=4)
    if colorbar:
        cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.046)
        cbar.set_label(KDE_DENSITY_LABEL)
    return mesh


def plot_activation_with_coagulation_heatmap(ax, fig, data, *, colorbar: bool = True):
    time, grid, heatmap = data["heatmaps"]["activation_with_coagulation"]
    mesh = _plot_heatmap(ax, time, grid, heatmap, data["heatmap_norm"])
    ax.set_title("With coagulation", pad=4)
    if colorbar:
        cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.046)
        cbar.set_label(KDE_DENSITY_LABEL)
    return mesh



def plot_size_resolved_activation(ax, data) -> None:
    case = "activation_only"
    centers, rows = size_resolved_activation(
        data[case], data["dry_edges"], data["activation_radius"]
    )
    counts = np.isfinite(rows).sum(axis=0)
    mean = np.divide(np.nansum(rows, axis=0), counts, where=counts > 0,
                     out=np.full(centers.shape, np.nan))
    x = centers * 1e6
    color = CASE_COLORS[case]
    valid = counts > 0
    ax.plot(x[valid], mean[valid], color=color, lw=1.4, ls="--")
    ax.plot(x, mean, color=color, lw=1.9, label=CASE_LABELS[case])
    ax.fill_between(x, 0, mean, color=color, alpha=0.12, lw=0)

    ax.set_xscale("log")
    ax.set_xlabel(r"Current dry diameter ($\mu$m)")
    ax.set_ylabel("Activated fraction")
    ax.set_ylim(-0.04, 1.04)
    ax.grid(True, which="both", color="#d9d9d9", lw=0.45, alpha=0.65)
    ax.legend(loc="upper left")


def _finish_standalone(fig, ax, label: str, path) -> None:
    add_panel_label(ax, label)
    finish_panel(fig, path)


def save_standalone_panels(data) -> None:
    panel_specs = [
        ("a", lambda ax, fig: plot_mode_number(ax, data)),
        ("b", lambda ax, fig: plot_mean_wet_diameter(ax, data)),
        ("c", lambda ax, fig: plot_kernel_attribution(ax, data, "aitken")),
        ("d", lambda ax, fig: plot_kernel_attribution(ax, data, "droplet")),
        ("e", lambda ax, fig: plot_kernel_attribution(ax, data, "cross")),
        ("f", lambda ax, fig: plot_size_resolved_activation(ax, data)),
        (
            "g",
            lambda ax, fig: plot_activation_with_coagulation_heatmap(
                ax, fig, data, colorbar=True
            ),
        ),
        ("h", lambda ax, fig: plot_activation_only_heatmap(ax, fig, data, colorbar=True)),
    ]

    for label, plotter in panel_specs:
        fig, ax = plt.subplots(figsize=(3.5, 2.45))
        plotter(ax, fig)
        _finish_standalone(fig, ax, label, PANEL_PATHS[label])


def save_full_outputs(data) -> None:
    save_composite(data)
    save_standalone_panels(data)


def save_composite(data) -> None:
    fig = plt.figure(figsize=(7.2, 10.8), constrained_layout=True)
    gs = fig.add_gridspec(4, 2, height_ratios=[1.0, 1.0, 1.0, 1.15])
    axes = {
        "a": fig.add_subplot(gs[0, 0]),
        "b": fig.add_subplot(gs[0, 1]),
        "c": fig.add_subplot(gs[1, 0]),
        "d": fig.add_subplot(gs[1, 1]),
        "e": fig.add_subplot(gs[2, 0]),
        "f": fig.add_subplot(gs[2, 1]),
        "g": fig.add_subplot(gs[3, 0]),
        "h": fig.add_subplot(gs[3, 1]),
    }
    plot_mode_number(axes["a"], data)
    plot_mean_wet_diameter(axes["b"], data)
    plot_kernel_attribution(axes["c"], data, "aitken")
    plot_kernel_attribution(axes["d"], data, "droplet", legend=False)
    plot_kernel_attribution(axes["e"], data, "cross", legend=False)
    plot_size_resolved_activation(axes["f"], data)
    mesh = plot_activation_with_coagulation_heatmap(axes["g"], fig, data, colorbar=False)
    plot_activation_only_heatmap(axes["h"], fig, data, colorbar=False)
    cbar = fig.colorbar(mesh, ax=[axes["g"], axes["h"]], pad=0.015, fraction=0.035)
    cbar.set_label(KDE_DENSITY_LABEL)
    for label, ax in axes.items():
        add_panel_label(ax, label)
    save_png(fig, COMPOSITE_PATH)
    plt.close(fig)

def main() -> None:
    apply_publication_style()
    data = prepare_scene()
    save_full_outputs(data)
    print(f"Saved composite PNG: {COMPOSITE_PATH}")
    print(f"Saved {len(PANEL_PATHS)} panel PNGs: {PANEL_DIR}")

if __name__ == "__main__":
    main()
