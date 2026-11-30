"""Draw measured trial distributions and means for the four training arms."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = (
    ("v0.3.5", "0.3.5 · on", "#A14438", "--"),
    ("v0.3.5-control", "0.3.5 · off", "#3F754D", "-."),
    ("v0.3.6", "0.3.6 · on", "#126694", "-"),
    ("v0.3.6-control", "0.3.6 · off", "#74508A", ":"),
)
PANELS = (
    ("a  Training cross-entropy", "Mean cross-entropy (nats)", "train_ce", "log"),
    ("b  Held-out cross-entropy", "Cross-entropy (nats)", "heldout_ce", "log"),
    ("c  Matched queries", "Both answers correct (%)", "matched_accuracy", "%"),
    ("d  Three-pair extrapolation", "Correct answers (%)", "extrapolation_accuracy", "%"),
)


def style_axes(ax, label, scale):
    ax.set_xlim(-200, 10200)
    ax.set_ylabel(label)
    ax.xaxis.set_major_locator(FixedLocator(range(0, 10001, 2000)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.grid(axis="y", color="#DCE2E8", linewidth=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#AAB7C2")
    ax.axvline(1000, color="#94A4B1", linewidth=1.0, linestyle=":", zorder=0)
    if scale == "%":
        ax.set_ylim(-2.5, 103.5)
        ax.set_yticks(range(0, 101, 25))
    else:
        ax.set_yscale("log")


def curves(trials, name, key, scale):
    histories = [trial["history"] for trial in trials[name]]
    steps = np.asarray([row["step"] for row in histories[0]])
    ys = np.asarray([[row[key] for row in h] for h in histories], dtype=np.float64)
    if scale == "%":
        return steps, ys * 100
    keep = np.isfinite(ys).all(axis=0)
    assert np.all(ys[:, keep] > 0), key
    return steps[keep], ys[:, keep]


def save(fig, opts, name):
    opts.mkdir(parents=True, exist_ok=True)
    fig.savefig(opts / name, dpi=180, facecolor="white")
    plt.close(fig)


def draw_retrieval(trials, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.975, top=0.866, bottom=0.095, hspace=0.32, wspace=0.16)
    for i, (ax, (name, label, color, _)) in enumerate(zip(axes.flat, ARMS)):
        x, y = curves(trials, name, "heldout_accuracy", "%")
        low, high = np.quantile(y, [0.10, 0.90], axis=0)
        ax.fill_between(x, low, high, color=color, alpha=0.14, linewidth=0)
        ax.plot(x, y.T, color=color, alpha=0.27, linewidth=0.85, solid_capstyle="round")
        ax.plot(x, y.mean(axis=0), color=color, linewidth=2.55, marker="o", markersize=2.8, zorder=3)
        ax.set_title(f"{chr(97+i)}  {label}", loc="left", fontsize=12, fontweight="bold", pad=10)
        style_axes(ax, "Correct answers (%)" if i % 2 == 0 else None, "%")
    for ax in axes[-1, :]:
        ax.set_xlabel("Optimizer updates")

    legend = (
        Line2D([0], [0], color="#637485", alpha=0.45, lw=1.0, label="Individual trial"),
        Patch(facecolor="#637485", alpha=0.15, label="10th–90th percentile"),
        Line2D([0], [0], color="#263847", lw=2.4, marker="o", markersize=3, label="Mean across seeds"),
    )
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.52, 0.962), ncol=3, frameon=False)
    save(fig, output, "packed_recompute_trials_accuracy.png")


def draw_diagnostics(trials, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.95), sharex=True)
    fig.subplots_adjust(left=0.098, right=0.975, top=0.85, bottom=0.09, hspace=0.37, wspace=0.34)
    for ax, (title, label, key, scale) in zip(axes.flat, PANELS):
        for name, arm_label, color, linestyle in ARMS:
            x, y = curves(trials, name, key, scale)
            ax.plot(x, y.T, color=color, alpha=0.15, linewidth=0.75, zorder=1)
            ax.plot(x, y.mean(axis=0), label=arm_label, color=color, linestyle=linestyle,
                    linewidth=2.15, zorder=3)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=9)
        style_axes(ax, label, scale)
    for ax in axes[-1, :]:
        ax.set_xlabel("Optimizer updates")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, fontsize=9, frameon=False, loc="upper center",
               title="Whole-block recomputation", title_fontsize=9,
               bbox_to_anchor=(0.52, 0.962), handlelength=2.7)
    save(fig, output, "packed_recompute_trials_diagnostics.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "measurements.json")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelcolor": "#273341",
        "text.color": "#192634",
        "xtick.color": "#364453",
        "ytick.color": "#364453",
    })
    data = json.loads(args.input.read_text())
    assert len(data["seeds"]) == 10
    assert all(len(data["trials"][name]) == 10 for name, *_ in ARMS)
    draw_retrieval(data["trials"], args.output)
    draw_diagnostics(data["trials"], args.output)


if __name__ == "__main__":
    main()
