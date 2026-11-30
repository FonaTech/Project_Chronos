"""Draw the measured training diagnostic from the published run logs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE.parent.parent / "docs" / "assets" / "packed_recompute_10000.png"

# Line styles and markers distinguish the configurations in grayscale.
RUNS = (
    ("v0.3.5", "0.3.5 · on", "#A14438", "o", "--"),
    ("v0.3.5-control", "0.3.5 · off", "#3F754D", "^", "-."),
    ("v0.3.6", "0.3.6 · on", "#126694", "s", "-"),
    ("v0.3.6-control", "0.3.6 · off", "#74508A", "D", ":"),
    ("v0.3.6-control-repeat", "0.3.6 · off (repeat)", "#9A671A", "v", (0, (6, 2, 1, 2))),
)
PANELS = (
    ("a  Held-out retrieval", "Correct answers (%)",
     lambda r: r["heldout"]["accuracy"] * 100, "%"),
    ("b  Matched queries", "Both queries correct (%)",
     lambda r: 100 * r["heldout"]["paired_queries_both_correct"] / r["heldout"]["paired_queries_n"], "%"),
    ("c  Training loss", "Mean cross-entropy (nats)",
     lambda r: r["train_ce_recent"], "log"),
    ("d  Three-pair extrapolation", "Correct answers (%)",
     lambda r: r["longer"]["accuracy"] * 100, "%"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "measurements.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    runs = json.loads(args.input.read_text())["runs"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelcolor": "#273341",
        "text.color": "#192634",
        "xtick.color": "#364453",
        "ytick.color": "#364453",
    })
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharex=True)
    fig.subplots_adjust(left=0.096, right=0.975, top=0.852, bottom=0.09, hspace=0.35, wspace=0.32)

    for ax, (title, label, value, scale) in zip(axes.flat, PANELS):
        for run, legend, color, marker, linestyle in RUNS:
            history = runs[run]["history"]
            points = [(record["step"], value(record)) for record in history]
            x, y = zip(*((step, score) for step, score in points if score is not None))
            ax.plot(x, y, label=legend, color=color, marker=marker, linestyle=linestyle,
                    linewidth=1.65, markersize=4.2, markeredgewidth=0.6)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=9)
        ax.set_ylabel(label)
        ax.set_xlim(-250, 10250)
        ax.xaxis.set_major_locator(FixedLocator(range(0, 10001, 2000)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.grid(axis="y", color="#DCE2E8", linewidth=0.7)
        ax.axvline(1000, color="#8F9EAA", linewidth=1.0, linestyle=":", zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#B5BFC8")
        if scale == "log":
            ax.set_yscale("log")
        else:
            ax.set_ylim(-3, 104)
            ax.set_yticks(range(0, 101, 25))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0, symbol=""))

    for ax in axes[-1, :]:
        ax.set_xlabel("Optimizer updates")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, fontsize=9, frameon=False, loc="upper center",
               title="Whole-block recomputation", title_fontsize=9,
               bbox_to_anchor=(0.52, 0.962), handlelength=2.5)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
