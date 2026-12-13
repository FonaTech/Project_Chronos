"""Print plates for the kernel and runtime. Labels name the adjacent operations.

Schematic geometry only. Axis-free examples are not expert activations or benchmark results.
"""

from __future__ import annotations

import math
import plate as p
from plate import (
    INK,
    NAVY,
    SUB,
    PAPER,
    GRID,
    RULE,
    TEAL,
    CYAN,
    RED,
    GOLD,
    WHITE,
    PAL,
    text,
    rect,
    poly,
    path,
    line,
    circle,
    arrow,
    tip,
    heading,
    tile,
)


def layer(name):
    p.plane = name


def sheet(height, *dividers):
    p.H = height
    layer("01 Paper")
    rect(0, 0, p.W, height, PAPER)
    for x in range(56, 1650, 27):
        for y in range(96, height - 40, 27):
            circle(x, y, 1.2, GRID)
    for y in (*dividers, height - 42):
        line(45, y, 1635, y, RULE, 1.9)
        for x in (45, 1635):
            line(x, y - 6, x, y + 6, SUB, 1.6)


def legend(x, y, s, c, dash=None):
    arrow(x, y - 8, x + 56, y - 8, c, 3.7, dash)
    text(x + 74, y, s, 23, c, 600, "start")


def label(x, y, s, c=INK, size=25):
    text(x, y, s, size, c, 600)


def grid(x, y, rows, cols, w, h, pal="blue", highlight=None, selected=()):
    """A face-on array. A highlighted row denotes lookup. Selected cells encode IDs."""
    top, front, right, dark, edge = PAL[pal]
    rect(x, y, w, h, top, edge, 2, 2)
    for row in range(rows):
        for col in range(cols):
            color = (
                GOLD
                if row == highlight or (row, col) in selected
                else (right if (row + 2 * col) % 3 == 1 else front)
            )
            rect(
                x + 3 + col * (w - 3) / cols,
                y + 3 + row * (h - 3) / rows,
                (w - 3) / cols - 2.5,
                (h - 3) / rows - 2.5,
                color,
            )


def die(x, y, pal="blue", r=51, mode="matrix"):
    """Axonometric function with an etched schematic of its operation."""
    top, front, right, dark, edge = PAL[pal]
    for shift in (13, 0):
        pt, face = tile(x, y - r * 0.49 - 10 + shift, r, r, 9, pal)
        for j in range(4, int(r) - 3, 6):
            line(*pt(j, r, 2), *pt(j, r, 7), edge, 1.5)
    n = 7 if r > 44 else 5
    gap = (r - 8) / n
    for j in range(n):
        for i in range(n):
            if mode in ("local", "causal") and (j > i or (mode == "local" and i - j > 2)):
                continue
            col = (
                (right if (i + j) % 4 else dark)
                if mode != "matrix"
                else (front if (i + 2 * j) % 3 else right)
            )
            if mode == "expert" and (i, j) in ((1, 3), (3, 2)):
                col = GOLD
            face(4 + i * gap, 4 + j * gap, gap - 1, gap - 1, col)


def add(x, y, r=21, c=INK, kind="plus"):
    circle(x, y, r, PAPER, c, 3)
    if kind == "plus":
        line(x - r * 0.5, y, x + r * 0.5, y, c, 3.5)
        line(x, y - r * 0.5, x, y + r * 0.5, c, 3.5)
    elif kind == "join":
        poly(
            [(x, y - r * 0.58), (x + r * 0.58, y), (x, y + r * 0.58), (x - r * 0.58, y)],
            GOLD,
            c,
            1.6,
        )
    else:
        circle(x, y, 5, c)


def norm(x, y):
    circle(x, y, 39, PAPER, INK, 3)
    for i in range(7):
        h = (8, 12, 15, 24, 15, 12, 8)[i]
        line(x + 8 * (i - 3), y - h, x + 8 * (i - 3), y + h, RED if i == 3 else CYAN, 4)


def wave(x, y, col=CYAN, span=85):
    for j in range(5):
        v = (j - 2) * 7
        path(
            f"M{x} {y + v} c{span * 0.35} 0 {span * 0.32} {-v * 3 + 47} {span * 0.53} {-v * 2} "
            f"S{x + span * 0.8} {y + v} {x + span} {y + v}",
            col,
            2.1,
        )


def bank(x, y, mode="blue", count=3):
    for i in range(count - 1, -1, -1):
        die(x + (1 - i) * 19, y + 13 * (i - 1), mode, 51, "expert")


def forward(_cfg):
    """Token lookup and vocabulary projection bracket a physical stack. Two loop orders reuse the same weights. A conditioned branch mixes with its unconditioned input."""
    sheet(1176, 465)
    line(844, 507, 844, 1088, RULE, 2)
    layer("02 Signal and parameter tie")
    heading(48, 68, "a", "From token to logits")
    legend(1002, 66, "Hidden state", INK)
    legend(1325, 66, "Loop state", RED)
    # The tie refers to parameters, not a shortcut through the hidden-state computation.
    path("M291 177 V152 Q291 124 319 124 H1419 Q1447 124 1447 152 V177", SUB, 2.5, dash="7 7")
    rect(694, 102, 348, 46, PAPER)
    label(868, 132, "Optional weight tying", SUB, 23)
    for x1, x2 in (
        (149, 223),
        (357, 442),
        (629, 703),
        (982, 1057),
        (1248, 1275),
        (1366, 1398),
        (1501, 1553),
    ):
        arrow(x1, 255, x2, 255, INK, 4)
    path("M982 255 V388 Q982 409 961 409 H727 Q706 409 706 388 V255", RED, 4.4)
    tip(706, 273, "up", RED, 15)
    circle(982, 255, 6, RED)
    circle(706, 255, 6, RED)
    tip(845, 409, "left", RED, 15)
    path("M662 255 V389 Q662 409 642 409 H474", CYAN, 3, dash="7 7")
    tip(474, 409, "left", CYAN, 14)
    circle(662, 255, 5, CYAN)
    text(451, 417, "Lookahead", 23, CYAN, 600, "end")
    layer("03 Token and vocabulary")
    for j in range(4):
        rect(53 + j * 23, 229, 18, 53, (CYAN, GOLD, TEAL, SUB)[j], radius=3)
    grid(236, 185, 10, 7, 110, 136, "blue", highlight=4)
    grid(1405, 186, 7, 10, 84, 135, "blue")
    norm(1321, 255)
    for j, h in enumerate((11, 57, 22, 88, 120, 32, 13)):
        rect(1562 + j * 11, 313 - h, 8, h, TEAL if j == 4 else SUB, radius=2)
    for x, s in ((99, "IDs"), (291, "Lookup"), (1321, "Norm"), (1447, "Head"), (1599, "Logits")):
        label(x, 362, s)
    layer("04 Physical stack")
    p.block(535, 251, "blue", True)
    p.block(1154, 251, "teal", True)
    for j, cl in enumerate(("teal", "blue", "teal", "blue")):
        die(765 + j * 51, 231 + (j % 2) * 39, cl, 47, "expert")
    label(535, 362, "Prelude")
    label(842, 362, "Recurrent groups")
    label(1154, 362, "Coda")
    layer("05 Execution orders")
    heading(48, 542, "b", "Order of execution")
    legend(568, 540, "Call order", INK)
    for i, (desc, seq) in enumerate([("Layer order", "AABB"), ("Block order", "ABAB")]):
        y = 724 + i * 239
        text(77, y - 91, desc, 26, INK, 600, "start")
        for j, ch in enumerate(seq):
            x = 140 + j * 193
            if j:
                arrow(x - 125, y, x - 68, y, INK, 3.6)
            die(x, y, "teal" if ch == "A" else "blue", 57, "local" if ch == "A" else "causal")
            label(x, y + 77, ch, TEAL if ch == "A" else CYAN, 23)
    layer("06 Controller")
    heading(890, 542, "c", "One recurrent call")
    # The outer residual starts at h, upstream of both conditioning embeddings.
    y = 821
    wave(910, y)
    arrow(1006, y, 1110, y, INK, 4)
    circle(1050, y, 5, INK)
    add(1140, y, 25)
    arrow(1167, y, 1241, y, INK, 4)
    p.block(1337, 819, "blue")
    arrow(1429, y, 1474, y, INK, 4)
    add(1511, y, 31, RED, "join")
    arrow(1545, y, 1621, y, INK, 4)
    path("M1050 821 V1007 Q1050 1033 1076 1033 H1485 Q1511 1033 1511 1007 V860", INK, 3.8)
    tip(1511, 860, "up", INK, 15)
    for j in range(9):
        rect(1071 + j * 16, 663, 13, 34, TEAL if j % 3 else GOLD, radius=2)
    arrow(1140, 708, 1140, 790, TEAL, 4)
    label(1140, 635, "Loop + group", TEAL, 24)
    label(1511, 635, "Step size", RED, 24)
    for j in range(6):
        rect(1462 + j * 17, 663, 13, 34, PAL["copper"][j % 3], radius=2)
    arrow(1511, 708, 1511, 780, RED, 4)
    label(951, 900, "Input")
    label(1140, 900, "Condition")
    label(1337, 931, "Block")
    label(1576, 900, "Mix", RED)
    label(1280, 1082, "Original state", SUB, 23)


def funnel(x, y, colour=CYAN, expand=False):
    for i in range(8):
        u, v = (i - 3.5) * 14, (i - 3.5) * 4
        if expand:
            u, v = v, u
        path(f"M{x} {y + u} C{x + 49} {y + u} {x + 46} {y + v} {x + 100} {y + v}", colour, 2.2)


def swiglu(x, y):
    for e in (-1, 1):
        path(
            f"M{x} {y} H{x + 16} Q{x + 28} {y} {x + 28} {y + 13 * e} V{y + 51 * e} H{x + 61}",
            INK,
            3,
        )
        tip(x + 61, y + 51 * e, "right", INK, 11)
        grid(x + 68, y + 51 * e - 29, 4, 6, 80, 58, "blue" if e < 0 else "teal")
        path(f"M{x + 156} {y + 51 * e} H{x + 194} V{y + 20 * e}", INK, 3)
        tip(x + 194, y + 21 * e, "up" if e > 0 else "down", INK, 10)
    circle(x + 194, y, 18, PAPER, INK, 2.8)
    for s in (-1, 1):
        line(x + 187, y - 7 * s, x + 201, y + 7 * s, INK, 2.7)
    arrow(x + 212, y, x + 252, y, INK, 3.4, size=12)
    grid(x + 260, y - 37, 6, 4, 58, 74, "slate")


def blocks(_cfg):
    """Each attention variant can feed a dense or expert network. Both sublayers have their own normalization and residual. Only the routed branch uses top-k scores."""
    sheet(1190, 446)
    line(827, 485, 827, 1103, RULE, 2)
    layer("02 Residual additions")
    heading(48, 67, "a", "Two residual paths")
    legend(1054, 65, "Main path", INK)
    legend(1347, 65, "Residual", RED)
    for start, end in ((174, 717), (818, 1362)):
        path(
            f"M{start} 240 V145 Q{start} 123 {start + 22} 123 H{end - 22} Q{end} 123 {end} 145 V205",
            RED,
            4.3,
        )
        tip(end, 205, "down", RED, 16)
        circle(start, 240, 6, RED)
    for x1, x2 in (
        (146, 251),
        (345, 447),
        (619, 683),
        (749, 894),
        (986, 1092),
        (1265, 1327),
        (1394, 1518),
    ):
        arrow(x1, 240, x2, 240, INK, 4)
    wave(50, 240)
    wave(1534, 240, TEAL)
    for x in (298, 941):
        norm(x, 240)
        label(x, 356, "RMSNorm")
    for x in (717, 1362):
        add(x, 240, 27)
    for x, s in ((94, "Input"), (1576, "Output")):
        label(x, 356, s)
    layer("03 Attention and feed-forward stages")
    for x, col, kind, s in (
        (535, "blue", "causal", "Attention"),
        (1179, "teal", "expert", "Feed-forward"),
    ):
        die(x, 240, col, 73, kind)
        label(x, 356, s, CYAN if col == "blue" else TEAL)
    layer("04 Attention alternatives")
    heading(48, 516, "b", "Attention by layer")
    text(72, 610, "MLA", 27, CYAN, 700, "start")
    text(72, 887, "SWA", 27, TEAL, 700, "start")
    # The diagonal is causal. The local panel truncates older key positions.
    for j in (0, 1):
        yy = 706 + 277 * j
        colour = TEAL if j else CYAN
        for row in range(10):
            for col in range(10):
                x, y = 77 + 16 * col, yy - 80 + 16 * row
                if col <= row and (not j or row - col < 3):
                    rect(x, y, 14, 14, colour if col != row else GOLD, radius=1)
                else:
                    rect(x, y, 14, 14, GRID, radius=1)
        label(156, yy + 120, "Window" if j else "Causal", SUB, 23)
        line(302, yy - 75, 302, yy + 75, RULE, 1.8)
    # Representation of the same history through compression or tail expiry.
    grid(370, 646, 8, 4, 72, 120)
    funnel(453, 706, CYAN)
    grid(561, 681, 3, 8, 167, 50, "blue")
    label(547, 826, "Latent cache", CYAN)
    for j in (0, 1):
        for k in range(12):
            x = 370 + k * 30
            y = 931 + 57 * j
            if k < 4:
                path(f"M{x} {y} h24 v45 h-24 Z", RULE, 1.8, dash="5 4")
            else:
                rect(x, y, 24, 45, PAL["teal"][1 + j] if k < 11 else GOLD, TEAL, 1.5, 1)
        text(757, y + 31, "K" if j == 0 else "V", 23, TEAL, 700)
    label(546, 1103, "Bounded tail", TEAL)
    layer("05 Parallel expert branches")
    heading(871, 516, "c", "Feed-forward alternatives")
    text(900, 610, "Dense", 26, INK, 700, "start")
    swiglu(1124, 664)
    label(1236, 566, "Activated", CYAN, 21)
    arrow(947, 664, 1111, 664, INK, 3.7)
    arrow(1457, 664, 1579, 664, INK, 3.7)
    label(1236, 778, "Linear", TEAL, 21)
    label(1435, 768, "Down projection", SUB, 21)
    line(899, 825, 1610, 825, RULE, 1.7)
    text(900, 879, "MoE", 26, INK, 700, "start")
    # Router controls only the selected expert sum. The shared mean is ungated.
    arrow(918, 980, 1057, 980, INK, 3.5)
    circle(1000, 980, 5, INK)
    path("M1000 980 V902 H1287 M1000 980 V1059 H1287", INK, 3.4)
    for y in (902, 1059):
        tip(1287, y, "right", INK, 12)
        path(f"M1400 {y} H1508 V{950 if y == 902 else 1010}", INK, 3.4)
        tip(1508, 950 if y == 902 else 1010, "down" if y == 902 else "up", INK, 12)
    die(1110, 980, "copper", 44, "expert")
    path("M1162 980 H1210 Q1230 980 1230 961 V930 H1303", RED, 3.6, dash="7 6")
    tip(1303, 930, "right", RED, 12)
    label(1110, 1035, "Gate", RED, 22)
    die(1347, 902, "blue", 44, "expert")
    die(1347, 1059, "teal", 44)
    label(1347, 860, "Routed sum", CYAN, 22)
    label(1347, 1120, "Shared mean", TEAL, 22)
    add(1508, 980, 23)
    arrow(1535, 980, 1599, 980, INK, 3.7)


def partition(x, y, pal, marked=()):
    """Fixed membership with highlighted dispatches, independent of the resident set."""
    c = PAL[pal]
    rect(x, y, 244, 85, c[0], c[3], 2.3, 7)
    for k in range(5):
        u = x + 14 + 44 * k
        rect(u + 5, y + 17, 36, 53, c[2], c[4], 1.7, 2)
        rect(
            u,
            y + 13,
            36,
            53,
            GOLD if k in marked else c[2] if pal == "copper" else c[1],
            c[4],
            1.7,
            2,
        )
        for j in range(5):
            line(u + 6, y + 22 + j * 8, u + 29, y + 22 + j * 8, c[3], 1.7)


def community(cx, cy, pal, rotation):
    pts = [
        (
            cx + 60 * math.cos(rotation + i * math.tau / 5),
            cy + 47 * math.sin(rotation + i * math.tau / 5),
        )
        for i in range(5)
    ]
    for k, (u, v) in enumerate(pts):
        for x, y in pts[k + 1 :]:
            line(u, v, x, y, PAL[pal][2], 2.6)
    for u, v in pts:
        circle(u, v, 11, PAL[pal][1], PAL[pal][4], 2.2)


def communities(_cfg):
    """Training uses fixed ID groups and a separate token-level page objective. Offline clustering can create a different storage map from coactivation traces."""
    sheet(1186, 503)
    line(875, 543, 875, 1108, RULE, 2)
    layer("02 Token streams")
    heading(48, 65, "a", "Fixed groups during training")
    rect(1212, 38, 25, 25, GOLD, INK, 1.7, 2)
    text(1254, 60, "Selected expert", 24, INK, 600, "start")
    # Colour here names a fixed group. Paths cross from one document to its
    # dominant group and to an occasional out-of-budget dispatch.
    for idx, (y, col, pal) in enumerate([(177, TEAL, "teal"), (379, CYAN, "blue")]):
        label(169, y - 54, "Document " + ("A" if idx == 0 else "B"), col)
        for j in range(8):
            rect(61 + j * 28, y - 19, 23, 38, PAL[pal][1 + (j % 3 == 0)], col, 1.4, 3)
        arrow(299, y, 372, y, INK, 3.7)
        die(431, y, pal, 48, "expert")
        label(431, y + 77, "Router", INK, 22)
    for y, ty, col, dash in [
        (177, 154, TEAL, None),
        (177, 254, RED, "7 7"),
        (379, 411, CYAN, None),
        (379, 301, RED, "7 7"),
    ]:
        path(f"M486 {y} C570 {y} 583 {ty} 687 {ty}", col, 4, dash=dash)
        tip(687, ty, "right", col, 15)
    layer("03 Cluster budget")
    for i, (y, pal, marked) in enumerate(
        [(113, "teal", (0, 1, 3)), (238, "copper", (2,)), (363, "blue", (1, 2, 4))]
    ):
        partition(705, y, pal, marked)
        col = PAL[pal][3]
        path(f"M962 {y + 5} h12 v75 h-12", col, 2.6)
        text(997, y + 51, ("Group A", "Spill", "Group B")[i], 24, col, 600, "start")
    # Entropy is evaluated on the aggregate of the document distributions.
    line(1184, 117, 1184, 447, RULE, 2)
    for x, colors in [(1316, (TEAL, TEAL, TEAL, RED)), (1516, (CYAN, CYAN, CYAN, RED))]:
        for j, color in enumerate(colors):
            rect(x - 63 + 32 * j, 175, 26, 40, color, INK, 1.2, 2)
        path(f"M{x} 224 C{x} 281 1416 242 1416 289", INK, 3.4)
    tip(1416, 298, "down", INK, 14)
    for j, c in enumerate((TEAL, TEAL, TEAL, RED, RED, CYAN, CYAN, CYAN)):
        rect(1289 + j * 32, 311, 26, 40, c, INK, 1.2, 2)
    label(1414, 148, "Across streams")
    label(1414, 404, "Group balance", TEAL)
    layer("04 Per-token page ranking")
    heading(48, 578, "b", "Expert budget per token")
    for i, (title, col, sel) in enumerate(
        [("Current IDs", TEAL, (1, 3, 4)), ("Prior IDs", CYAN, (1, 3, 5))]
    ):
        y = 738 + i * 207
        label(185, y - 56, title, col, 24)
        for j in range(6):
            rect(
                74 + 38 * j,
                y - 28,
                30,
                56,
                col if j in sel else PAPER,
                col if j in sel else RULE,
                2.2,
                3,
            )
        path(
            f"M319 {y} H377 Q399 {y} 399 {y + (19 if i == 0 else -19)} V{803 if i == 0 else 883}",
            col,
            3.8,
        )
        tip(399, 803 if i == 0 else 883, "down" if i == 0 else "up", col, 14)
    add(399, 843, 32, INK, "join")
    label(401, 1034, "Fixed ranking", SUB, 23)
    arrow(441, 843, 511, 843, INK, 4)
    # Pulses inside a detached shortlist and an outside challenger.
    for i, hot in enumerate((True, True, True, False, False, False)):
        y = 669 + i * 69
        col = "teal" if hot else "copper" if i == 3 else "slate"
        die(577, y, col, 41, "expert")
    path("M637 633 h13 v209 h-13", TEAL, 3.1)
    path("M637 850 h13 v202 h-13", RED, 3.1)
    label(747, 737, "Inside", TEAL, 23)
    label(747, 940, "Outside", RED, 23)
    path("M671 805 h46 v71 h-46", SUB, 2.7)
    circle(717, 840, 5, RED)
    text(735, 847, "Gap", 22, INK, 600, "start")
    label(436, 1103, "Same document only", INK, 22)
    layer("05 Offline coactivation graph")
    heading(919, 578, "c", "Offline repacking")

    # Coactivation graph is illustrative. Only within-community edges are dense.
    def node(x, y, angle, i):
        theta = angle + i * math.tau / 5
        return x + 60 * math.cos(theta), y + 47 * math.sin(theta)

    for a, b in [
        (node(1079, 707, 0.11, 1), node(1213, 841, 1.23, 2)),
        (node(1079, 707, 0.11, 4), node(1427, 707, 2.73, 1)),
        (node(1213, 841, 1.23, 4), node(1427, 707, 2.73, 4)),
        (node(1079, 707, 0.11, 0), node(1427, 707, 2.73, 0)),
    ]:
        line(*a, *b, "#ABC2C7", 2.5, "7 5")
    community(1079, 707, "teal", 0.11)
    community(1213, 841, "blue", 1.23)
    community(1427, 707, "copper", 2.73)
    label(1330, 642, "Traces", INK, 23)
    path("M1020 910 v12 H1511 v-12", SUB, 2.6)
    arrow(1266, 922, 1266, 976, INK, 3.7)
    for i, pal in enumerate(("teal", "blue", "copper")):
        x = 1030 + 233 * i
        for j in range(5):
            die(x + j * 25 - 41, 1017, pal, 32)
    label(1272, 1103, "Repacked files", INK, 24)


def array_chip(cx, cy, pal="teal"):
    """Compute tile with package pads, interconnect and a matrix core."""
    for off in (18, 7, 0):
        pt, face = tile(cx, cy - 75 + off, 139, 139, 8, "slate" if off else pal)
    for u in range(6, 135, 6):
        for v in (4, 131):
            face(u, v, 3, 4, GOLD)
            face(v, u, 4, 3, GOLD)
    c = PAL[pal]
    face(15, 15, 109, 109, c[2], c[4], 1.4)
    for i in range(4):
        for j in range(4):
            face(19 + i * 26, 19 + j * 26, 23, 23, c[0], c[3], 1)
            for s in range(4):
                face(21 + i * 26 + s * 5, 21 + j * 26, 3, 19, c[1] if s != 2 else c[2])


def bundle(x, y, end, col=TEAL, direction="right"):
    u, v = sorted((x, end))
    for delta in (-7, 0, 7):
        line(
            u if direction == "right" else u + 11,
            y + delta,
            v - 11 if direction == "right" else v,
            y + delta,
            col,
            2.4,
        )
    tip(end, y, direction, col, 21)
    mid = (u + v) / 2
    for k in (-1, 0, 1):
        rect(mid + k * 23 - 8, y - 11, 16, 22, PAPER, col, 1.8, 1.8)
        rect(mid + k * 23 - 5, y - 8, 10, 16, GOLD if k == 0 else PAL["teal"][1])


def kernel(_cfg):
    """MLX inference reuses arrays in unified memory. CUDA can copy pinned weights to a device. Paged MLX training reads and writes routed AdamW state separately."""
    sheet(1294, 455, 818)
    layer("02 Unified memory")
    heading(48, 64, "a", "MLX decode")
    legend(1040, 63, "Payload", TEAL)
    legend(1304, 63, "Request", CYAN, "8 7")
    # Expert payload remains in the same unified memory as the compute kernel.
    path("M1100 201 V140 Q1100 116 1076 116 H260 Q238 116 238 139 V165", CYAN, 3.4, dash="8 7")
    tip(238, 166, "down", CYAN, 13)
    rect(488, 95, 351, 39, PAPER)
    label(664, 124, "Missing expert ID", CYAN, 23)
    p.storage_device(211, 172)
    label(240, 410, "SSD pages")
    p.slots(679, 210)
    bundle(412, 265, 543)
    label(706, 410, "Evaluated arrays", TEAL)
    # A thin bracket binds both ends to one physical memory domain.
    path("M565 177 v-15 H1261 v15", TEAL, 2.5)
    label(920, 192, "Unified memory", TEAL, 22)
    grid(1044, 216, 6, 8, 146, 109, "teal", selected=((1, 4), (3, 4), (5, 4)))
    arrow(866, 266, 1029, 266, INK, 4)
    label(1117, 410, "Expert slices")
    arrow(1204, 266, 1358, 266, INK, 4)
    array_chip(1506, 269, "teal")
    label(1505, 410, "Compute")
    layer("03 Host and device")
    heading(48, 515, "b", "Torch with CUDA")
    p.storage_device(199, 550)
    label(226, 775, "SSD pages")
    bundle(401, 640, 537)
    p.slots(646, 593)
    label(672, 775, "Host memory", TEAL)
    bundle(823, 640, 1010)
    label(911, 594, "H2D", TEAL, 22)
    die(1117, 633, "blue", 80, "expert")
    label(1117, 775, "Device cache")
    arrow(1212, 640, 1358, 640, INK, 3.8)
    label(1287, 601, "Wait", SUB, 22)
    array_chip(1506, 636, "blue")
    label(1506, 775, "Compute")
    layer("04 Paged training state")
    heading(48, 885, "c", "MLX optimizer paging")
    p.storage_device(187, 968)
    label(219, 1210, "SSD state", INK)
    bundle(401, 1028, 639)
    label(519, 992, "Read", TEAL, 23)
    bundle(639, 1120, 401, RED, "left")
    label(519, 1170, "Write", RED, 23)
    for i in range(3):
        grid(692 + i * 30, 986 + i * 30, 6, 8, 155, 117, ("slate", "blue", "teal")[i])
    label(795, 1210, "FP32 state tile", TEAL)
    arrow(938, 1069, 1052, 1069, INK, 4)
    path("M1102 1107 V1130 Q1102 1149 1082 1149 H919", RED, 3.7)
    tip(919, 1149, "left", RED, 14)
    add(1102, 1069, 39, INK, "join")
    label(1102, 1210, "AdamW")
    arrow(1102, 951, 1102, 1016, INK, 4)
    label(1102, 924, "Gradient", SUB, 22)
    arrow(1158, 1069, 1336, 1069, INK, 4)
    for j in range(3):
        grid(1375 + 26 * j, 985 + j * 23, 7, 9, 168, 123, "slate" if j < 2 else "blue")
    label(1482, 1210, "Model weights")


def file_stack(cx, cy):
    """Each row represents a physical layer. An expert page spans all rows."""
    for i in range(5, -1, -1):
        pt, face = tile(cx, cy + i * 22, 174, 80, 12, "slate")
        for j in range(5):
            face(
                6 + 33 * j, 6, 30, 68, GOLD if j == 2 else PAL["blue"][1 if j % 2 else 2], INK, 1.3
            )
            for k in range(4):
                line(*pt(10 + 33 * j, 17 + k * 15), *pt(32 + 33 * j, 17 + k * 15), INK, 1.5)
        poly([pt(72, 80), pt(102, 80), pt(102, 80, 12), pt(72, 80, 12)], GOLD, INK, 1.2)
    for j in (72, 102):
        line(*pt(j, 0), *pt(j, 0, -32), RED, 2)


def tiers(_cfg):
    """Files can contain several expert IDs. One page gathers the same ID across physical layers. Exact demand loading is distinct from approximate shared fallback."""
    sheet(1190, 465)
    line(835, 514, 835, 1107, RULE, 2)
    layer("02 Storage layout")
    heading(48, 66, "a", "From cluster file to layer slice")
    rect(1257, 40, 23, 23, GOLD, INK, 1.7, 2)
    text(1296, 61, "Requested ID", 24, INK, 600, "start")
    file_stack(159, 119)
    label(208, 421, "Cluster file")
    # Highlighted pages carry all layers of one ID. A single dispatch uses one slice.
    for j in range(6):
        y = 160 + j * 31
        path(
            f"M{170 + j * 0.15} {205 + j * 22} C364 {291 + j * 14} 370 {y} 483 {y}", "#B9653D", 2.2
        )
        rect(491, y - 10, 158, 22, GOLD, INK, 1.9, 3)
        for k in range(13):
            line(499 + 11.5 * k, y - 6, 499 + 11.5 * k, y + 7, INK, 1.1)
    label(568, 421, "Expert page")
    path("M667 146 h17 v184 h-17", SUB, 2.5)
    arrow(690, 238, 816, 238, TEAL, 4.3)
    # A finite number of warm residents, including the requested one.
    for idx, cl in enumerate(("slate", "copper", "teal")):
        for j in range(6):
            col = PAL[cl][1] if idx != 1 else GOLD
            rect(840 + 97 * idx, 137 + j * 35, 84, 29, col, PAL[cl][4], 1.8, 2)
            for k in range(4):
                line(
                    849 + 97 * idx + k * 20,
                    142 + j * 35,
                    849 + 97 * idx + k * 20,
                    161 + j * 35,
                    PAL[cl][3],
                    2,
                )
    path("M835 354 v10 h284 v-10", TEAL, 3)
    label(977, 421, "Warm capacity")
    rect(933, 237, 93, 38, "none", RED, 3)
    path("M1027 255 H1118 Q1130 255 1130 242 V212 Q1130 198 1142 198 H1277", PAPER, 12)
    path("M1027 255 H1118 Q1130 255 1130 242 V212 Q1130 198 1142 198 H1277", RED, 3.8)
    tip(1277, 198, "right", RED, 15)
    grid(1306, 147, 8, 5, 84, 117, "blue")
    grid(1414, 147, 8, 5, 84, 117, "teal")
    grid(1522, 163, 5, 8, 113, 84, "copper")
    for x, s in ((1348, "Gate"), (1456, "Up"), (1578, "Down")):
        label(x, 310, s, SUB, 21)
    label(1465, 421, "Layer projections")
    layer("03 Coalesced demand")
    heading(48, 538, "b", "MLX in-flight read")
    # Time runs left to right. The second request joins an outstanding read.
    legend(73, 620, "Pending", CYAN, "7 7")
    legend(401, 620, "Ready", TEAL)
    for y, s, col in [(754, "Prefetch", CYAN), (950, "Demand", RED)]:
        text(68, y + 8, s, 24, col, 600, "start")
        line(209, y, 783, y, RULE, 1.7)
    circle(243, 754, 8, CYAN)
    arrow(254, 754, 565, 754, CYAN, 3.7, "8 7")
    for x in (272, 349, 426, 503):
        rect(x, 723, 49, 20, "#D4EAF5", CYAN, 1.5, 2)
    circle(579, 754, 11, TEAL)
    path("M579 766 V934 Q579 950 597 950 H654", TEAL, 4)
    tip(654, 950, "right", TEAL, 15)
    circle(373, 950, 8, RED)
    path("M373 950 V769", RED, 3, dash="8 6")
    tip(373, 768, "up", RED, 14)
    path("M373 976 v13 H578 v-13", SUB, 2.7)
    label(476, 1031, "Wait", SUB, 23)
    label(438, 849, "Join", RED, 23)
    die(719, 950, "teal", 48, "expert")
    label(719, 1031, "Execute", TEAL, 23)
    arrow(217, 1083, 782, 1083, INK, 2.7, size=12)
    text(87, 1091, "Time", 22, SUB, 600, "start")
    layer("04 Cold-miss policies")
    heading(879, 538, "c", "Torch cold misses")
    text(910, 620, "Synchronous", 25, INK, 600, "start")
    die(986, 712, "copper", 56, "expert")
    arrow(1055, 712, 1184, 712, TEAL, 3.8)
    die(1252, 712, "blue", 53)
    arrow(1316, 712, 1454, 712, TEAL, 3.8)
    die(1522, 712, "teal", 56, "expert")
    for x, s in [(986, "Request"), (1252, "Load"), (1522, "Exact")]:
        label(x, 792, s, INK, 23)
    line(911, 829, 1607, 829, RULE, 1.7)
    text(910, 887, "Asynchronous", 25, INK, 600, "start")
    die(986, 995, "copper", 56, "expert")
    path("M1054 995 H1118 V929 H1380", CYAN, 3, dash="8 7")
    tip(1380, 929, "right", CYAN, 15)
    for j in range(5):
        rect(1400 + j * 40, 907, 31, 45, PAL["blue"][j % 3], INK, 1.7, 2)
    label(1297, 902, "Queue", CYAN, 22)
    path("M1118 995 V1048 H1380", RED, 3.8)
    tip(1380, 1048, "right", RED, 15)
    die(1488, 1048, "slate", 54)
    label(1488, 1119, "Shared fallback", RED, 23)
    label(986, 1080, "Request", INK, 23)


def lookahead(_cfg):
    """The router computes the current token output. Before its forward, MLX can combine the previous forecast, the sampled ID and access history to request weights."""
    sheet(1184, 502)
    layer("02 Activation branches")
    heading(48, 65, "a", "Current dispatch")
    legend(924, 63, "Activation", INK)
    legend(1240, 63, "Gate weights", RED, "7 6")
    wave(66, 241)
    arrow(161, 241, 306, 241, INK, 3.9)
    label(116, 318, "Hidden state")
    circle(232, 241, 6, INK)
    # The gate never replaces the expert input. The shared path stays ungated.
    path("M232 241 V129 H678 M232 241 V393 H778", INK, 3.7)
    tip(677, 129, "right", INK, 15)
    tip(778, 393, "right", INK, 15)
    die(389, 241, "copper", 69, "expert")
    label(389, 339, "Gate", RED)
    for i in range(9):
        rect(518 + i * 14, 216, 11, 50, GOLD if i in (1, 6) else "#CBDBDC", INK, 1)
    arrow(469, 241, 504, 241, RED, 3.7, "7 6")
    label(580, 309, "Top-k", RED, 23)
    for x in (765, 985):
        die(x, 190, "blue", 56, "expert")
        path(f"M{x} 129 V148", INK, 3.4)
        tip(x, 148, "down", INK, 12)
        path(f"M{x} 225 V285 H1098", INK, 3.6)
        add(x, 240, 15, RED, "join")
    path("M677 129 H985", INK, 3.6)
    path("M655 241 H743", RED, 3.7, dash="7 6")
    tip(746, 241, "right", RED, 12)
    path("M677 241 V265 H948 Q957 265 957 254 V240 H966", PAPER, 8)
    path("M677 241 V265 H948 Q957 265 957 254 V240 H966", RED, 3.5, dash="7 6")
    tip(967, 240, "right", RED, 12)
    tip(1098, 285, "right", INK, 14)
    add(1130, 285, 22)
    label(1172, 227, "Routed sum", CYAN)
    die(869, 393, "teal", 61)
    arrow(944, 393, 1132, 393, INK, 3.6)
    label(869, 471, "Shared mean", TEAL, 24)
    path("M1159 285 H1365 V312 M1132 393 H1365 V369", INK, 3.6)
    tip(1365, 312, "down", INK)
    tip(1365, 369, "up", INK)
    add(1365, 341, 24)
    arrow(1394, 341, 1490, 341, INK, 3.7)
    wave(1506, 341, TEAL)
    label(1545, 429, "Output")
    layer("03 Available signals")
    heading(48, 573, "b", "Causal prefetch in MLX")
    legend(1042, 571, "Hint", CYAN, "7 7")
    legend(1272, 571, "Weight page", TEAL)
    # No current hidden states are consulted at planning time.
    for y, s, sub, cl in [
        (700, "Previous step", "Future head", "blue"),
        (860, "Sampled ID", "Current head", "teal"),
        (1020, "Past accesses", "Usage history", "slate"),
    ]:
        text(75, y + 8, s, 24, INK, 600, "start")
        arrow(284, y, 380, y, CYAN, 3.4, "7 7")
        if y < 1000:
            die(443, y, cl, 52, "expert")
        else:
            for i in range(6):
                rect(396 + i * 16, y - 21, 12, 42, PAL[cl][i % 4], INK, 1.2, 2)
        label(443, y + 77, sub, PAL[cl][3], 22)
        path(f"M508 {y} H543 C650 {y} 634 860 722 860", CYAN, 3.3, dash="7 7")
    tip(729, 860, "right", CYAN)
    layer("04 Planner and store")
    for i in (2, 1, 0):
        die(818, 840 + i * 23, "blue", 74, "expert")
    label(818, 1000, "Planner")
    arrow(912, 860, 1018, 860, CYAN, 3.5, "7 7")
    for i in range(7):
        color = GOLD if i < 2 else PAL["slate"][i % 3]
        rect(1038 + i * 23, 821, 18, 78, color, INK, 1.6, 2)
    label(1118, 1000, "Queue")
    arrow(1217, 860, 1324, 860, CYAN, 3.5, "7 7")
    p.slots(1437, 817)
    label(1464, 1000, "Ready pages", TEAL)
    bundle(1458, 746, 1574)
    path("M1458 778 V746", TEAL, 3.6)
    path("M1574 746 H1617 V693", TEAL, 3.6)
    tip(1617, 692, "up", TEAL, 14)
    text(1634, 661, "For dispatch", 23, TEAL, 600, "end")
