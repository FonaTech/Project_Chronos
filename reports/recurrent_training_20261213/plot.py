"""Reproduce the measured panels from measurements.json. Python 3.10+, Matplotlib and NumPy.

No training, model or corpus is needed. The panel manifest records every value,
scope, unit and JSON pointer. In particular the per-call curve is a calculation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "chronos-mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
INK, TEAL, BLUE, CORAL = "#153B50", "#08786F", "#216D99", "#AE4B2D"
GREY, SECONDARY, GRID, PAPER = "#677886", "#52646F", "#CEDBD9", "#FAFAF6"
DATA = json.loads((HERE / "measurements.json").read_text())
PANELS = {}
MIB = 1024**2


def configure():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "font.weight": "normal",
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "axes.edgecolor": SECONDARY,
            "axes.labelcolor": INK,
            "axes.labelsize": 7.5,
            "axes.axisbelow": True,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.color": SECONDARY,
            "ytick.color": SECONDARY,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "text.color": INK,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "lines.linewidth": 1.55,
            "lines.markersize": 5,
            "lines.markeredgewidth": 0.65,
            "grid.color": GRID,
            "grid.linewidth": 0.55,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "chronos-037",
            "axes.unicode_minus": False,
        }
    )


def point(panel, name, key, unit, scope, factor=1, estimated=False):
    obj = DATA
    for part in key.strip("/").split("/"):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    val = obj * factor
    entry = dict(
        label=name,
        value=val,
        unit=unit,
        scope=scope,
        source="measurements.json",
        page="#" + key,
        exp_or_sim="estimated" if estimated else "measured",
        multiplier=factor,
    )
    PANELS.setdefault(panel, []).append(entry)
    return val


def layout(number, title, description, titles, note):
    fig = plt.figure(figsize=(180 / 25.4, (101.25 if len(titles) == 3 else 90) / 25.4))
    fig.text(0.035, 0.903, title, fontsize=12.4, weight="bold")
    fig.text(0.035, 0.83, description, fontsize=7.3, color=SECONDARY)
    fig.add_artist(
        plt.Line2D([0.035, 0.968], [0.781, 0.781], lw=0.65, color=GRID, transform=fig.transFigure)
    )
    fig.text(0.035, 0.046, note, fontsize=6.7, color=SECONDARY)
    if len(titles) == 3:
        slots = [(0.090, 0.238), (0.408, 0.231), (0.729, 0.239)]
        start = [0.036, 0.353, 0.674]
    else:
        slots = [(0.099, 0.371), (0.570, 0.396)]
        start = [0.035, 0.513]
    result = []
    for i, (x, w) in enumerate(slots):
        head, unit = titles[i]
        fig.text(start[i], 0.707, "abc"[i], fontsize=9, weight="bold", color=CORAL)
        fig.text(start[i] + 0.026, 0.707, head, fontsize=8.5, weight="bold")
        fig.text(start[i] + 0.026, 0.645, unit, fontsize=6.9, color=SECONDARY)
        ax = fig.add_axes([x, 0.231, w, 0.365] if len(titles) == 2 else [x, 0.213, w, 0.385])
        ax.grid(axis="y")
        result.append(ax)
    return fig, result


def line(ax, x, y, color, marker="o", style="-", estimated=False):
    ax.plot(
        x,
        y,
        ls=style,
        c=color,
        marker=marker,
        markerfacecolor=PAPER if estimated else color,
        markeredgecolor=color if estimated else PAPER,
        markeredgewidth=1 if estimated else 0.7,
        clip_on=False,
    )


def key(fig, x, y, entries, step=0.11):
    for i, (name, c, shape) in enumerate(entries):
        xx = x + i * step
        fig.add_artist(
            plt.Line2D([xx], [y + 0.007], marker=shape, ms=4.8, color=c, transform=fig.transFigure)
        )
        fig.text(xx + 0.013, y - 0.002, name, color=INK, size=6.8)


def values(ax, xs, ys, color, fmt, dy=5):
    for x, y in zip(xs, ys):
        ax.annotate(
            fmt.format(y),
            (x, y),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            va="bottom" if dy >= 0 else "top",
            size=6.9,
            color=color,
            weight="bold",
            bbox=dict(fc=PAPER, ec="none", pad=0.35),
        )


def quality():
    fig, (a, b, c) = layout(
        2,
        "Prediction quality at matched token counts",
        "One development seed  ·  15M trained on 3.28M tokens  ·  30M trained on 9.44M tokens",
        [
            ("15M learning curves", "Cross-entropy  /  nats per token"),
            ("15M controls", "Perplexity after 400 updates"),
            ("30M depth sweep", "Cross-entropy  /  nats per token"),
        ],
        "Filled symbols show measurements. Each depth curve reuses one checkpoint. The controls are separately trained.",
    )
    cond = "15M, 81,920 development labels, 8,192 training tokens per update"
    for name, col, m, style in [
        ("a_base", GREY, "o", "-"),
        ("a_oldft", INK, "^", "--"),
        ("a_d1", BLUE, "s", ":"),
        ("a_new", TEAL, "o", "-"),
    ]:
        prefix = f"/small/arms/{name}/trajectory/"
        xs = [point("2a", name, prefix + str(i) + "/step", "update", cond) for i in range(4)]
        ys = [point("2a", name, prefix + str(i) + "/ce", "nat/token", cond) for i in range(4)]
        line(a, xs, ys, col, m, style)
    a.set_xscale("log", base=2)
    a.xaxis.set_major_locator(FixedLocator(xs))
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.set_xlim(45, 450)
    a.set_ylim(5.65, 8.10)
    a.set_yticks([6, 6.5, 7, 7.5, 8])
    a.set_xlabel("Optimizer updates", labelpad=3)
    # Horizontal bars use a full zero baseline. Labels are aligned to the same origin.
    names = [
        ("a_base", "Original", GREY),
        ("c_default", "Code only", GREY),
        ("a_oldft", "LR tuned", INK),
        ("a_d1", "One pass", BLUE),
        ("a_new", "Full loop", TEAL),
        ("f_g2", "Pair", TEAL),
    ]
    b.spines["left"].set_visible(False)
    b.grid(False)
    b.grid(axis="x")
    b.set_yticks([])
    for i, (name, desc, col) in enumerate(names):
        score = point("2b", name, f"/small/arms/{name}/trajectory/3/ppl", "perplexity", cond)
        y = 5 - i
        b.barh(y, score, height=0.72, color=col)
        b.text(14, y, desc, ha="left", va="center", fontsize=6.1, color="white", weight="bold")
        b.text(
            score + 19,
            y,
            f"{score:.0f}",
            ha="left",
            va="center",
            fontsize=6.8,
            color=col,
            weight="bold",
        )
    b.set_ylim(-0.54, 5.54)
    b.set_xlim(0, 1020)
    b.set_xticks([0, 400, 800])
    b.set_xlabel("Perplexity", labelpad=3)
    cond = "30M, 61,440 development labels, same weights at three depth caps"
    for name, col, m, style in [
        ("b30_default", GREY, "o", "-"),
        ("b30_same", BLUE, "s", "--"),
        ("p30_g2", TEAL, "D", "-"),
    ]:
        prefix = f"/medium/arms/{name}/"
        ys = [
            point("2c", name, prefix + k, "nat/token", cond)
            for k in ("truncated_ce/1", "truncated_ce/4", "trajectory/1/ce")
        ]
        line(c, [1, 4, 8], ys, col, m, style)
        if name == "p30_g2":
            values(c, [1, 4, 8], ys, col, "{:.2f}", -5)
    c.set_xticks([1, 4, 8])
    c.set_yticks([6, 6.5, 7, 7.5])
    c.set_xlim(0.30, 8.70)
    c.set_ylim(5.66, 7.69)
    c.set_xlabel("Depth limit", labelpad=3)
    c.text(
        4.7,
        7.41,
        "Original",
        color=GREY,
        fontsize=6.7,
        weight="bold",
        bbox=dict(fc=PAPER, ec="none", pad=0.5),
    )
    c.text(3.6, 6.56, "Same LR", color=BLUE, fontsize=6.7, weight="bold")
    c.text(6.2, 6.13, "Pair", color=TEAL, fontsize=6.7, weight="bold")
    key(
        fig,
        0.050,
        0.094,
        [
            ("Original", GREY, "o"),
            ("LR tuned", INK, "^"),
            ("One pass", BLUE, "s"),
            ("Full loop", TEAL, "o"),
        ],
        0.105,
    )
    return fig


def pages():
    fig, (a, b, c) = layout(
        3,
        "How expert residency changes disk traffic",
        "Same 240 decode steps per arm  ·  10 prompts  ·  48-token prefill excluded  ·  Uncached page reader",
        [
            ("15M cache hits", "Hit rate  /  %"),
            ("15M disk reads", "Process reads  /  MiB"),
            ("30M capacity", "Process reads  /  MiB, log scale"),
        ],
        "Off, Base and Strong are training settings. macOS attributes disk reads to the process. Each mark is measured.",
    )
    cond = "15M, six resident expert IDs out of 24, 240 positions, MLX forecast"
    labels = ("Off", "Base", "Strong")
    x = np.arange(3)
    for k, col, m, style, dy in [
        ("hit_rate", GREY, "s", "--", 5),
        ("first_use_hit_rate", TEAL, "o", "-", -5),
    ]:
        rate = [
            point("3a", n + " " + k, f"/paging/{n}/{k}", "percent", cond, 100)
            for n in ("a_noeco", "a_new", "a_hi")
        ]
        line(a, x, rate, col, m, style)
        values(a, x, rate, col, "{:.1f}", dy)
    a.set_xticks(x, labels)
    a.set_ylim(60, 108)
    a.set_xlim(-0.33, 2.33)
    a.set_yticks([60, 70, 80, 90, 100])
    a.set_xlabel("Page objective")
    volumes = [
        point("3b", n, f"/paging/{n}/counts/os_disk_read_bytes", "MiB", cond, 1 / MIB)
        for n in ("a_noeco", "a_new", "a_hi")
    ]
    b.bar(x, volumes, color=[GREY, TEAL, BLUE], width=0.61)
    values(b, x, volumes, INK, "{:.1f}", 4)
    b.set_xticks(x, labels)
    b.set_xlabel("Page objective")
    b.set_ylim(0, 480)
    b.set_yticks([0, 100, 200, 300, 400])
    cond = "30M, fixed pair checkpoint, varying resident capacity, 240 positions, MLX forecast"
    names = ["p30_g2", "p30_g2_5", "p30_g2_6", "p30_g2_8", "p30_g2_12"]
    cap = [point("3c", n, f"/paging/{n}/pages", "pages", cond) for n in names]
    read = [
        point("3c", n, f"/paging/{n}/counts/os_disk_read_bytes", "MiB", cond, 1 / MIB)
        for n in names
    ]
    c.set_yscale("log")
    c.set_ylim(42, 6500)
    c.set_yticks([50, 200, 1000, 4000])
    c.yaxis.set_major_formatter(ScalarFormatter())
    c.yaxis.set_minor_locator(NullLocator())
    line(c, cap, read, TEAL, "o")
    c.set_xlim(3.53, 12.7)
    c.set_xticks(cap)
    c.set_xlabel("Resident page limit")
    for i, (xpos, mb) in enumerate(zip(cap, read)):
        c.annotate(
            f"{mb:,.0f}",
            (xpos, mb),
            xytext=(5 if i < 4 else -2, 2 if i < 4 else 6),
            textcoords="offset points",
            ha="left" if i < 4 else "center",
            weight="bold",
            color=TEAL,
            fontsize=6.7,
            bbox=dict(fc=PAPER, ec="none", pad=0.45),
        )
    key(
        fig,
        0.05,
        0.094,
        [("First use per ID and token", TEAL, "o"), ("All selections", GREY, "s")],
        0.207,
    )
    fig.text(0.622, 0.092, "30M expert weights per page   2.25 MiB", color=SECONDARY, size=6.7)
    return fig


def memory():
    fig, (a, b) = layout(
        4,
        "Two different memory costs",
        "Persistent attention tensors in one sequence  ·  Training peaks over 16 optimizer updates",
        [
            ("30M decode", "Cache payload  /  MiB"),
            ("15M training", "Peak active MLX memory  /  MiB"),
        ],
        "Open symbols show a calculated storage baseline. Filled marks show measurements. Training bars share a zero baseline.",
    )
    cond = "30M pair, single sequence, six physical layers, maximum depth eight, SWA window 1,024"
    for mode, field, col, sym, name, dy in [
        ("auto", "hypothetical_one_slot_per_call", GREY, "o", "Per call", 0),
        ("auto", "bytes", TEAL, "o", "BF16", 3),
        ("int8", "bytes", BLUE, "s", "INT8", -5),
    ]:
        est = field != "bytes"
        # The adjacent 1,024 / 1,025 boundary is recorded separately in the JSON.
        points = [256, 512, 1024, 2048, 4096]
        y = [
            point("4a", name, f"/kv/bf16/modes/{mode}/{n}/{field}", "MiB", cond, 1 / MIB, est)
            for n in points
        ]
        line(a, points, y, col, sym, "--" if est else "-", est)
        a.annotate(
            f"{y[-1]:.2f}",
            (points[-1], y[-1]),
            xytext=(6, dy),
            textcoords="offset points",
            ha="left",
            va="center",
            color=col,
            weight="bold",
            size=6.8,
        )
    a.axvline(1024, color=SUBTLE, linewidth=0.8, zorder=0, ls=":")
    a.text(1150, 15.0, "Window limit", color=SECONDARY, size=6.7, va="center")
    a.set_ylabel("")
    a.set_xticks([0, 1024, 2048, 3072, 4096])
    a.set_yticks([0, 4, 8, 12, 16])
    a.set_ylim(0, 17)
    a.set_xlim(0, 5200)
    a.set_xlabel("Context length in tokens")
    key(fig, 0.052, 0.094, [("BF16", TEAL, "o"), ("INT8", BLUE, "s")], 0.087)
    fig.text(0.234, 0.092, "Dashed line   KV per call", size=6.8, color=GREY)
    cond = "15M, 8,192 training tokens per update, sequence 256, 16 steps, identical final weights in each pair"
    names = [("m7_full", "m7_full_rec"), ("m7_g1", "m7_g1_rec"), ("m7_low", "m7_disk")]
    for i, (col, delta) in enumerate([(GREY, -0.20), (TEAL, 0.20)]):
        x = np.arange(3) + delta
        vals = [
            point(
                "4b",
                pair[i],
                f"/memory/arms/{pair[i]}/mlx_training_peak_bytes",
                "MiB",
                cond,
                1 / MIB,
            )
            for pair in names
        ]
        b.bar(x, vals, width=0.373, color=col)
        values(b, x, vals, INK, "{:.0f}", 3.3)
    b.set_ylim(0, 4000)
    b.set_yticks([0, 1000, 2000, 3000, 4000])
    b.set_xticks([0, 1, 2], ["Full loop", "One group", "Paging"])
    b.set_xlabel("Within-pair comparison")
    key(fig, 0.537, 0.094, [("Reference", GREY, "s"), ("Recompute or page", TEAL, "s")], 0.127)
    return fig


SUBTLE = "#9CB1B1"


def verify(fig):
    fig.canvas.draw()
    painter = fig.canvas.get_renderer()
    boxes = []
    for txt in fig.findobj(matplotlib.text.Text):
        if not txt.get_visible() or not txt.get_text():
            continue
        box = txt.get_window_extent(painter)
        if box.width < 1 or box.height < 1:
            continue
        if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
            raise ValueError(f"Out of bounds: {txt.get_text()}")
        for label, prev in boxes:
            overlap = matplotlib.transforms.Bbox.intersection(box, prev)
            if overlap and min(overlap.width, overlap.height) > 1.0:
                raise ValueError(f"Overlapping labels: {txt.get_text()} / {label}")
        boxes.append((txt.get_text(), box))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--pdf", action="store_true")
    parser.add_argument("--svg", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    configure()
    for name, draw in [("quality", quality), ("pages", pages), ("memory", memory)]:
        fig = draw()
        fig.set_dpi(args.dpi)
        fig.canvas.draw()
        verify(fig)
        fig.savefig(args.out / (name + ".png"), dpi=args.dpi)
        if args.pdf:
            fig.savefig(args.out / (name + ".pdf"), metadata={"CreationDate": None})
        if args.svg:
            fig.savefig(args.out / (name + ".svg"), metadata={"Date": None})
        plt.close(fig)
        print(name, "checked")
    record = {"panels": [{"panel": key, "values": rows} for key, rows in PANELS.items()]}
    (args.out / "panel_data.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
