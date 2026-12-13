"""Projection and differentiation paths for the recurrent training release."""

import math
from plate import (
    INK,
    SUB,
    PAPER,
    GRID,
    RULE,
    TEAL,
    CYAN,
    RED,
    GOLD,
    PAL,
    text,
    rect,
    line,
    circle,
    arrow,
    tip,
    heading,
    path,
)
from drawings import layer, sheet, legend, label, grid, die, add, norm, wave, funnel


def winding(x, y, color, span=130):
    """A succession of rotated basis pairs on a common longitudinal axis."""
    for j in range(11):
        a = j * math.pi / 5
        cx = x + j * span / 10
        w, h = 11 * math.cos(a), 31 * math.sin(a)
        line(cx - w, y - h, cx + w, y + h, color, 2)
        circle(cx - w, y - h, 4, PAPER, color, 1.8)
        circle(cx + w, y + h, 4, color)


def mask(x, y):
    for j in range(7):
        for i in range(7):
            fill = GRID if i > j else GOLD if i == j else PAL["blue"][1 + (i + j) % 3]
            rect(x + i * 14, y + j * 14, 12, 12, fill, radius=1.2)


def strip(x, y, pal, count=10, highlight=None, dashed=False):
    colors = PAL[pal]
    for j in range(count):
        xx = x + 42 * j
        if dashed:
            path(f"M{xx} {y} h36 v60 h-36 z", colors[2], 1.8, PAPER, "5 5")
        else:
            rect(xx, y, 36, 60, GOLD if j == highlight else colors[1 + j % 2], colors[4], 2, 2)
            for d in range(4):
                line(xx + 7, y + 12 + 12 * d, xx + 29, y + 12 + 12 * d, colors[4], 1.3)


def mla(_cfg):
    """In expanded latent attention, direct queries meet keys from a shared latent. Only the writer appends history."""
    sheet(1190, 665)
    heading(48, 59, "a", "Expanded latent attention")
    legend(940, 58, "Direct query", CYAN)
    legend(1270, 58, "Latent path", TEAL)
    layer("02 Input and direct queries")
    wave(48, 327, CYAN, 87)
    label(97, 405, "Input")
    arrow(139, 327, 192, 327)
    circle(198, 327, 7, INK)
    path("M198 327 V172 Q198 147 223 147 H350", CYAN, 4)
    tip(350, 147, "right", CYAN)
    arrow(198, 263, 350, 263, CYAN)
    circle(198, 263, 5, CYAN)
    for y in (147, 263):
        grid(360, y - 35, 5, 7, 101, 70, "blue")
        arrow(470, y, 538, y, CYAN)
        norm(585, y)
    label(411, 353, "Projection", SUB, 23)
    label(585, 353, "RMSNorm", SUB, 23)
    arrow(631, 147, 984, 147, CYAN)
    label(790, 124, "Content", CYAN, 23)
    arrow(631, 263, 700, 263, CYAN)
    winding(729, 263, CYAN)
    arrow(879, 263, 984, 263, CYAN)
    label(795, 210, "RoPE", CYAN, 23)
    layer("03 Shared latent and projections")
    path("M198 335 V469 Q198 493 222 493 H260", TEAL, 4)
    tip(260, 493, "right", TEAL)
    funnel(273, 493, TEAL)
    arrow(383, 493, 414, 493, TEAL)
    norm(461, 493)
    arrow(507, 493, 542, 493, TEAL)
    grid(553, 444, 7, 3, 59, 98, "teal")
    label(299, 584, "Compress", TEAL, 23)
    label(461, 584, "RMSNorm", SUB, 23)
    label(597, 584, "Latent", TEAL, 23)
    line(620, 493, 665, 493, TEAL, 4)
    circle(665, 493, 6, TEAL)
    path("M665 493 V397 Q665 375 687 375 H716", TEAL, 4)
    tip(716, 375, "right", TEAL)
    path("M665 493 V580 Q665 605 690 605 H716", TEAL, 4)
    tip(716, 605, "right", TEAL)
    arrow(665, 493, 716, 493, TEAL)
    for y in (375, 493, 605):
        grid(725, y - 32, 5, 6, 91, 64, "teal")
    arrow(826, 375, 984, 375, TEAL)
    label(898, 352, "Content", TEAL, 22)
    arrow(826, 493, 854, 493, TEAL)
    winding(875, 493, TEAL, 75)
    arrow(968, 493, 984, 493, TEAL)
    label(910, 440, "RoPE", TEAL, 23)
    arrow(826, 605, 984, 605, TEAL)
    layer("04 Attention and output")
    # Stack the content and rotary fragments along the head dimension.
    for center, color, pal, key in ((205, CYAN, "blue", "Q"), (434, TEAL, "teal", "K")):
        grid(994, center - 93, 5, 5, 76, 89, pal)
        grid(994, center + 4, 5, 5, 76, 89, pal, highlight=3)
        label(1099, center - 23, key, color, 27)
        direct = 1 if key == "Q" else -1
        path(
            f"M1077 {center} H1130 Q1158 {center} 1158 {center + direct * 28} V{320 - direct * 36}",
            color,
            4,
        )
        tip(1158, 320 - direct * 36, "down" if direct > 0 else "up", color)
    circle(1158, 320, 27, PAPER, INK, 3)
    circle(1158, 320, 7, INK)
    arrow(1192, 320, 1237, 320)
    mask(1250, 272)
    label(1299, 201, "Scale and mask", INK, 23)
    label(1299, 420, "Softmax", INK, 24)
    arrow(1358, 320, 1420, 320)
    grid(994, 568, 5, 5, 76, 74, "teal")
    label(1100, 583, "V", TEAL, 27)
    path("M1077 605 H1426 Q1460 605 1460 571 V359", TEAL, 4)
    tip(1460, 359, "up", TEAL)
    circle(1460, 320, 30, PAPER, INK, 3)
    label(1460, 330, "Σ", INK, 28)
    label(1460, 250, "Weighted sum", INK, 22)
    arrow(1498, 320, 1540, 320)
    grid(1550, 268, 7, 5, 82, 104, "slate")
    label(1588, 421, "Output", INK, 23)
    layer("05 Persistent token history")
    heading(48, 727, "b", "Across tokens")
    line(779, 700, 779, 1100, RULE, 2)
    strip(85, 859, "teal", 12, 11)
    arrow(565, 802, 565, 849, RED)
    label(565, 785, "Append once", RED, 23)
    label(283, 815, "Latent history", TEAL)
    arrow(595, 889, 700, 889, TEAL)
    strip(85, 995, "blue", 12, dashed=True)
    label(328, 1101, "Optional rotated keys", CYAN, 23)
    arrow(595, 1025, 700, 1025, CYAN, 3, "8 7")
    label(677, 968, "Time", SUB, 23)
    layer("06 Transient reader access")
    heading(830, 727, "c", "Within one forward pass")
    label(1100, 805, "Writer view", TEAL)
    strip(867, 839, "teal", 11)
    line(878, 918, 1301, 918, TEAL, 3)
    line(878, 910, 878, 918, TEAL, 3)
    line(1301, 910, 1301, 918, TEAL, 3)
    arrow(1335, 869, 1461, 869, TEAL)
    die(1526, 869, "blue", 36, "causal")
    path("M1395 869 V1017 H1461", TEAL, 4)
    tip(1461, 1017, "right", TEAL)
    circle(1395, 869, 5, TEAL)
    die(1526, 1017, "blue", 36, "causal")
    label(1086, 970, "Shared keys and values", SUB, 23)
    for y in (869, 1017):
        arrow(1526, y - 84, 1526, y - 39, CYAN)
        label(1583, y - 56, "Q", CYAN, 26)
    label(1506, 1102, "Readers", INK, 23)
    label(1086, 1059, "No extra append", TEAL, 24)


def training(_cfg):
    """Shared projections and repeated embedding rows collect gradients in FP32. State weights may become zero before training stops executing blocks."""
    sheet(1200, 591)
    heading(48, 59, "a", "One projection, several attention calls")
    legend(1060, 57, "Forward", TEAL)
    legend(1350, 57, "Backward", RED)
    layer("02 Shared projection")
    die(172, 276, "teal", 61)
    label(172, 382, "KV projection")
    path("M172 224 V157 Q172 129 200 129 H337", TEAL, 4)
    tip(337, 129, "right", TEAL)
    grid(349, 86, 6, 4, 67, 86, "blue")
    grid(427, 86, 6, 4, 67, 86, "teal")
    label(422, 222, "FP32 view", TEAL)
    line(505, 129, 1483, 129, TEAL, 4)
    layer("03 Per-call operands")
    for j, x in enumerate((699, 1091, 1483)):
        circle(x, 129, 6, TEAL)
        arrow(x, 129, x, 178, TEAL)
        grid(x - 41, 190, 3, 7, 82, 46, "teal")
        arrow(x, 243, x, 278, TEAL)
        die(x, 336, "blue", 57, "causal")
        arrow(x - 148, 336, x - 72, 336, CYAN)
        label(x - 174, 345, "Q", CYAN, 26)
        label(x + 92, 222, "Cast", SUB, 22)
        label(x, 427, "First call" if not j else "Repeat " + str(j), INK, 24)
    layer("04 Adjoint reduction")
    for x in (699, 1091, 1483):
        path(
            f"M{x + 71} 336 H{x + 110} Q{x + 130} 336 {x + 130} 356 V490 Q{x + 130} 510 {x + 110} 510 H{x - 145}",
            RED,
            4,
        )
        tip(x - 145, 510, "left", RED)
    # The sum is at the shared view, before returning to the projection dtype.
    for x in (699, 1091):
        line(x + 110, 510, x + 248, 510, RED, 4)
        circle(x + 110, 510, 6, RED)
    line(554, 510, 465, 510, RED, 4)
    circle(421, 510, 33, PAPER, RED, 3)
    label(421, 521, "Σ", RED, 30)
    label(421, 444, "FP32 sum", RED, 24)
    path("M380 510 H200 Q172 510 172 482 V414", RED, 4)
    tip(172, 414, "up", RED)
    layer("05 Embedding scatter")
    line(767, 630, 767, 1118, RULE, 2)
    heading(48, 655, "b", "Repeated embedding rows")
    label(160, 751, "Token IDs", SUB)
    for j, chosen in enumerate((True, False, True, True, False, True)):
        x = 55 + j * 37
        rect(x, 797, 30, 60, GOLD if chosen else PAL["slate"][1], INK, 1.8, 3)
        if chosen:
            path(
                f"M{x + 15} 864 V{954 - j * 16} Q{x + 15} {994 - j * 16} {x + 43} {994 - j * 16} H300",
                RED,
                2.6,
            )
            tip(300, 994 - j * 16, "right", RED, 10)
    path("M309 908 h18 v97 h-18", RED, 3)
    arrow(334, 960, 390, 960, RED)
    circle(428, 960, 30, PAPER, RED, 3)
    label(428, 971, "Σ", RED, 29)
    label(425, 883, "FP32", RED)
    arrow(465, 960, 503, 960, RED)
    grid(514, 771, 9, 7, 176, 262, "blue", highlight=6)
    label(601, 1089, "Row gradient", INK, 24)
    label(156, 1089, "Same ID", INK, 24)
    layer("06 Adaptive mixture")
    heading(813, 655, "c", "Depth weights during training")
    for i, (x, lab, pal) in enumerate(
        (
            (905, "Below min", "slate"),
            (1114, "Active", "blue"),
            (1323, "Crossing", "teal"),
            (1532, "Halted", "slate"),
        )
    ):
        die(x, 820, pal, 39)
        label(x, 745, lab, SUB, 23)
        if i < 3:
            arrow(x + 55, 820, x + 154, 820, INK, 3)
        if i in (0, 3):
            line(x, 865, x, 941, SUB, 2.5, "6 6")
            line(x - 16, 941, x + 16, 941, SUB, 3)
            label(x, 990, "0", SUB, 27)
        else:
            arrow(x, 865, x, 916, TEAL)
            circle(x, 964, 36, PAPER, TEAL, 3)
            label(x, 973, "w" if i == 1 else "1−w", TEAL, 23)
    path("M1114 1005 V1032 Q1114 1057 1139 1057 H1183", TEAL, 4)
    tip(1183, 1057, "right", TEAL)
    path("M1323 1005 V1032 Q1323 1057 1298 1057 H1254", TEAL, 4)
    tip(1254, 1057, "left", TEAL)
    add(1219, 1057, 26, TEAL)
    label(1219, 1130, "Mixed state", INK, 24)
