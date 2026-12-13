#!/usr/bin/env python3
"""Build the Chronos architecture plates in editable SVG, outlined SVG, PDF and PNG.

No model weights, network, external drawings or data are needed. All figures
are schematics. Use --outdir to preview a new configuration. The default writes
the six kernel plates here and the three chapter illustrations one level up.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "chronos-mpl"))
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from matplotlib.font_manager import FontProperties, findfont

import plate
import drawings
import mechanisms

OUT = Path(__file__).resolve().parent
SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
WIDTH_MM = 180
FIGURES = {
    "forward": ("chronos_forward_stack", "Forward computation", drawings.forward),
    "blocks": ("chronos_block_interior", "Inside a physical transformer block", drawings.blocks),
    "communities": (
        "chronos_expert_communities",
        "Training objectives and expert layout",
        drawings.communities,
    ),
    "kernel": (
        "chronos_ssd_kernel",
        "Movement of expert weights and optimizer state",
        drawings.kernel,
    ),
    "mla": ("chronos_latent_attention", "Latent attention and writer ownership", mechanisms.mla),
    "training": (
        "chronos_shared_gradients",
        "Shared gradients and depth weights",
        mechanisms.training,
    ),
    "overview": (
        "architecture_stack",
        "A recurrent prefix with shared attention state",
        plate.overview,
    ),
    "tiers": ("lazy_tiers", "Expert residency and demand misses", drawings.tiers),
    "lookahead": ("router_lookahead", "Dispatch, prediction and causality", drawings.lookahead),
}


@dataclass(frozen=True)
class Architecture:
    """Symbolic annotations by default. A supplied configuration adds an identifier strip."""

    model_name: str = "Chronos v3"
    hidden_size: object = "d"
    prelude_layers: object = "P"
    recurrent_groups: object = "G"
    coda_layers: object = "C"
    recurrent_depth: object = "R"
    num_experts: object = "E"
    num_experts_per_tok: object = "k"
    num_shared_experts: object = "S"
    sliding_window_size: object = "W"
    intermediate_size: object = r"d_{\mathrm{ff}}"
    moe_intermediate_size: object = r"d_{\mathrm{e}}"
    lookahead_steps: object = "K"
    tie_word_embeddings: object = None
    use_moe: object = None
    recurrent_order: object = None

    def __post_init__(self):
        if isinstance(self.num_experts_per_tok, int) and isinstance(self.num_experts, int):
            if not 0 < self.num_experts_per_tok <= self.num_experts:
                raise ValueError("num_experts_per_tok must be in [1, num_experts]")

    @classmethod
    def from_mapping(cls, values):
        names = {f.name for f in fields(cls)}
        cfg = values.get("model_config", values)
        known = {k: v for k, v in cfg.items() if k in names}
        if "recurrent_groups" not in known and "num_hidden_layers" in cfg:
            known["recurrent_groups"] = (
                cfg["num_hidden_layers"] - cfg.get("prelude_layers", 0) - cfg.get("coda_layers", 0)
            )
        return cls(**known)


@lru_cache(None)
def font(weight):
    face = "bold" if weight >= 600 else "normal"
    return TTFont(findfont(FontProperties(family="DejaVu Sans", weight=face)))


@lru_cache(None)
def glyph(weight, ch):
    face = font(weight)
    name = face.getBestCmap()[ord(ch)]
    pen = SVGPathPen(face.getGlyphSet(), ntos=lambda n: f"{n:g}")
    face.getGlyphSet()[name].draw(pen)
    return pen.getCommands(), face["hmtx"][name][0]


def outline(svg, validate=True):
    """Preserve text in the original and make a second, font-independent copy."""
    root = ET.fromstring(svg)
    boxes, labels = [], []
    for group in root.findall(f"{{{SVG}}}g"):
        for node in group.findall(f"{{{SVG}}}text"):
            label, attr = node.text, node.attrib
            weight, size = int(attr["font-weight"]), float(attr["font-size"])
            scale = size / font(weight)["head"].unitsPerEm
            x, y = float(attr["x"]), float(attr["y"])
            run = [glyph(weight, c) for c in label]
            width = sum(a for _, a in run) * scale
            x -= {"middle": 0.5, "start": 0, "end": 1}[attr["text-anchor"]] * width
            # DejaVu Sans full cap height and room for descending glyphs.
            box = (x, y - 0.8 * size, x + width, y + 0.22 * size)
            if validate:
                if x < 3 or x + width > plate.W - 3 or box[1] < 3 or box[3] > plate.H - 3:
                    raise ValueError(f"lettering outside artboard: {label} at {box}")
                for other, box2 in zip(labels, boxes):
                    if (
                        min(box[2], box2[2]) > max(x, box2[0]) + 0.5
                        and min(box[3], box2[3]) > max(box[1], box2[1]) + 0.5
                    ):
                        raise ValueError(f"overlapping labels: {other} and {label}")
            boxes.append(box)
            labels.append(label)
            node.tag = f"{{{SVG}}}g"
            node.text = None
            node.attrib = {
                "fill": attr["fill"],
                "aria-label": label,
                "transform": f"translate({x:.4f} {y:g}) scale({scale:.8g} {-scale:.8g})",
            }
            offset = 0
            for path, advance in run:
                if path:
                    ET.SubElement(
                        node, f"{{{SVG}}}path", {"d": path, "transform": f"translate({offset} 0)"}
                    )
                offset += advance
    return ET.tostring(root, encoding="utf-8"), labels


def render(name, title, drawing, cfg, folder, formats, dpi, layers=None):
    plate.groups.clear()
    drawing(cfg)
    if cfg != Architecture():
        plate.plane = "99 Configuration"
        summary = (
            f"{cfg.model_name}    ·    d {cfg.hidden_size}    ·    P {cfg.prelude_layers}    ·    "
            f"G {cfg.recurrent_groups}    ·    C {cfg.coda_layers}    ·    R {cfg.recurrent_depth}    ·    "
            f"E {cfg.num_experts}    ·    k {cfg.num_experts_per_tok}    ·    S {cfg.num_shared_experts}    ·    "
            f"W {cfg.sliding_window_size}    ·    K {cfg.lookahead_steps}"
        )
        plate.rect(0, plate.H, plate.W, 62, plate.PAPER)
        plate.text(plate.W // 2, plate.H + 27, summary, 22, plate.SUB, 600)
        plate.H += 62
    names = sorted(plate.groups)
    description = (drawing.__doc__ or title).strip()
    svg = plate.svg(names, title, description)
    paths, labels = outline(svg)
    layout = dict(
        figure=name,
        size=[plate.W, plate.H],
        layers=names,
        labels=labels,
        minimum_font_pt=min(map(float, re.findall(r'font-size="([\d.]+)"', svg)))
        * WIDTH_MM
        / plate.W
        * 72
        / 25.4,
    )
    folder.mkdir(exist_ok=True, parents=True)
    if "svg" in formats:
        (folder / (name + ".svg")).write_text(svg, encoding="utf-8")
        (folder / (name + "_outlined.svg")).write_bytes(paths)
    if "png" in formats or "pdf" in formats or layers:
        import cairosvg

        w = round(WIDTH_MM / 25.4 * dpi)
        h = round(w * plate.H / plate.W)

        def raster(data, path):
            cairosvg.svg2png(bytestring=data, write_to=str(path), output_width=w, output_height=h)

        if "png" in formats:
            raster(paths, folder / (name + ".png"))
        if "pdf" in formats:
            points = WIDTH_MM / 25.4 * 72
            cairosvg.svg2pdf(
                bytestring=paths,
                write_to=str(folder / (name + ".pdf")),
                dpi=72,
                output_width=points,
                output_height=points * plate.H / plate.W,
            )
        if layers:
            sub = layers / name
            sub.mkdir(exist_ok=True, parents=True)
            for group in names:
                doc = plate.svg([group], title, description)
                (sub / (group + ".svg")).write_text(doc, encoding="utf-8")
                raster(outline(doc, False)[0], sub / (group + ".png"))
    return layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path)
    parser.add_argument(
        "--layers", type=Path, help="Separate, full-canvas layers for an external editor"
    )
    parser.add_argument("--config", type=Path, help="Optional symbolic configuration or model JSON")
    parser.add_argument(
        "--formats", nargs="+", choices=("png", "svg", "pdf"), default=("png", "svg", "pdf")
    )
    parser.add_argument("--layout-report", type=Path)
    parser.add_argument("--figures", choices=("all", *FIGURES), default="all")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    if not 72 <= args.dpi <= 2400:
        parser.error("--dpi must be in [72,2400]")
    cfg = (
        Architecture.from_mapping(json.loads(args.config.read_text()))
        if args.config
        else Architecture()
    )
    report = []
    for key, (name, title, fn) in FIGURES.items():
        if args.figures not in ("all", key):
            continue
        directory = args.outdir or (OUT if name.startswith("chronos_") else OUT.parent)
        result = render(name, title, fn, cfg, directory, args.formats, args.dpi, args.layers)
        print(f"{name} · {len(result['labels'])} labels · {len(result['layers'])} layers")
        report.append(result)
    if args.layout_report:
        args.layout_report.parent.mkdir(parents=True, exist_ok=True)
        args.layout_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
