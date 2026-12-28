"""Plot the continuous-coupling ensemble from a validated 20-run directory."""

import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py
import matplotlib.pyplot as plt
import numpy as np
import plot_activation_coagulation_comparison as base


def plot():
    stem = "activation_coagulation_comparison"
    if (root / (stem + ".png")).exists():
        raise FileExistsError(root / (stem + ".png"))
    base.DATA_PATH = root / (stem + ".h5")
    with h5py.File(base.DATA_PATH) as f:
        mode = f["cases/activation_with_coagulation"].attrs["coagulation_process"]
        if "VR_Direct" not in str(mode):
            raise ValueError("Expected a VariableRateDirect run")
    base.apply_publication_style()
    data = base.prepare_scene()
    fig, axes = plt.subplots(
        4,
        2,
        figsize=(7.2, 10.8),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 1.15]},
    )
    a, b, c, d, e, f, g, h = axes.flat
    base.plot_mode_number(a, data)
    base.plot_mean_wet_diameter(b, data)
    for ax, kind in zip([c, d, e], ["aitken", "droplet", "cross"]):
        base.plot_kernel_attribution(ax, data, kind, legend=ax is c)
        reps = data["activation_with_coagulation"]
        t, rates = base.dataset_series(reps, "rate_total_" + kind)
        low = (rates > 0).sum(axis=0) < len(reps) / 2
        if low.any():
            ax.fill_between(
                t,
                0,
                1,
                where=low,
                transform=ax.get_xaxis_transform(),
                color="white",
                alpha=0.62,
                lw=0,
            )
    base.plot_size_resolved_activation(f, data)
    for ax, name in ((g, "activation_with_coagulation"), (h, "activation_only")):
        t, x, spectrum = data["heatmaps"][name]
        # Uniform spacing in log10(diameter) and in time permits direct raster display.
        y = np.log10(x * 1e6)
        step = np.diff(y)[0] / 2
        mesh = ax.imshow(
            spectrum.T,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=[t[0] - 0.5, t[-1] + 0.5, y[0] - step, y[-1] + step],
            norm=data["heatmap_norm"],
            cmap="cividis",
        )
        ax.set_yticks(range(-2, 3), [rf"$10^{{{i}}}$" for i in range(-2, 3)])
        ax.set_ylabel(r"Wet diameter ($\mu$m)")
        ax.set_title(base.CASE_LABELS[name])
        ax.set_xlabel("Time (s)")
        ax.grid(False)
    for ax in (a, b, c, d, e, g, h):
        ax.set_xscale("linear")
        ax.set_xlim(0, 600)
        ax.set_xticks(np.arange(0, 601, 100))
    bar = fig.colorbar(mesh, ax=[g, h], pad=0.015, fraction=0.035)
    bar.set_label(base.KDE_DENSITY_LABEL)
    for label, ax in zip("abcdefgh", axes.flat):
        base.add_panel_label(ax, label)
    fig.supxlabel(
        "VR_Direct  ·  Faded areas in c–e have fewer than 10 eligible runs out of 20.",
        fontsize=7,
    )
    base.save_png(fig, root / (stem + ".png"), dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    plot()
