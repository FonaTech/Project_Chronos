"""Vector primitives and the worked example for make_arch.py. Coordinates use a top-left origin."""

from __future__ import annotations

from collections import defaultdict
from html import escape

W, H = 1680, 1260
INK, NAVY, SUB = "#16394A", "#102E3E", "#486270"
PAPER, GRID, RULE = "#FAFAF6", "#E8EEEB", "#BFCFCE"
TEAL, CYAN, RED = "#08786F", "#196995", "#BE4D2C"
GOLD, SAGE, WHITE = "#EFB460", "#70BEAE", "#FFFFFF"
# Each group is an independent plane. The file order also defines the layer stack.
groups = defaultdict(list)
plane = "01 Paper"
PAL = {
    "teal": ("#D6F1E9", "#7BCAB6", "#248A80", "#0A615F", "#123F49"),
    "blue": ("#DDEDF8", "#89C4E0", "#3885AE", "#215775", "#113748"),
    "slate": ("#E1E9E8", "#A6BCBF", "#668595", "#3C6070", "#16394A"),
    "copper": ("#FBE9D5", "#F3B978", "#DA7442", "#A14128", "#6A3127"),
}


def put(svg):
    groups[plane].append(svg)


def fmt(x):
    return f"{x:.2f}".rstrip("0").rstrip(".")


def xy(*pt):
    return " ".join(map(fmt, pt))


def path(d, stroke=INK, width=3, fill="none", dash=None):
    opt = f' stroke-dasharray="{dash}"' if dash else ""
    put(f'<path d="{d}" stroke="{stroke}" stroke-width="{width}" fill="{fill}"{opt}/>')


def line(x, y, u, v, color=INK, width=3, dash=None):
    path(f"M{xy(x, y)} L{xy(u, v)}", color, width, dash=dash)


def poly(points, fill, stroke="none", width=1):
    path("M" + " L".join(xy(*p) for p in points) + " Z", stroke, width, fill)


def circle(x, y, r, color, stroke="none", width=1):
    put(
        f'<circle cx="{fmt(x)}" cy="{fmt(y)}" r="{r}" fill="{color}" stroke="{stroke}" stroke-width="{width}"/>'
    )


def rect(x, y, w, h, fill, edge="none", width=1, radius=0):
    put(
        f'<rect x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}" rx="{radius}"'
        f' fill="{fill}" stroke="{edge}" stroke-width="{width}"/>'
    )


def text(x, y, s, size=25, color=INK, weight=500, anchor="middle", tracking=0, serif=False):
    font = "Georgia, serif" if serif else "DejaVu Sans, Arial, sans-serif"
    put(
        f'<text x="{x}" y="{y}" fill="{color}" font-family="{font}" font-weight="{weight}" '
        f'font-size="{size}" text-anchor="{anchor}" letter-spacing="{tracking}">{escape(s)}</text>'
    )


def tip(x, y, direction="right", color=INK, size=13):
    vx, vy = {"right": (1, 0), "left": (-1, 0), "up": (0, -1), "down": (0, 1)}[direction]
    pts = [(x, y)]
    for sign in (1, -1):
        pts.append(
            (x - size * vx + sign * size * 0.50 * vy, y - size * vy - sign * size * 0.50 * vx)
        )
    poly(pts, color)


def arrow(x, y, u, v, color=INK, width=4, dash=None, size=14):
    direct = ("right" if u > x else "left") if y == v else ("down" if v > y else "up")
    line(x, y, u, v, color, width, dash)
    tip(u, v, direct, color, size)


def heading(x, y, letter, title):
    text(x, y, letter, 33, RED, 700, "start")
    text(x + 47, y, title, 33, NAVY, 700, "start")


def tile(x, y, a, b, thickness, pal="teal", scale=1):
    top, front, right, dark, edge = PAL[pal]

    def at(u, v, h=0):
        return x + (u - v) * scale, y + (u + v) * scale * 0.49 + h

    def face(u, v, du, dv, color, stroke="none", width=1, z=0):
        poly(
            [at(u, v, z), at(u + du, v, z), at(u + du, v + dv, z), at(u, v + dv, z)],
            color,
            stroke,
            width,
        )

    poly([at(0, b), at(a, b), at(a, b, thickness), at(0, b, thickness)], front, edge, 1.7)
    poly([at(a, 0), at(a, b), at(a, b, thickness), at(a, 0, thickness)], right, edge, 1.7)
    face(0, 0, a, b, top, edge, 1.9)
    return at, face


def block(x, y, mode, muted=False):
    pal = "slate" if muted else mode
    c0, c1, c2, c3, edge = PAL[pal]
    # A shared feed-forward branch and a pair of routed selections on the top die.
    for index, shift in enumerate((57, 28, 0)):
        pt, face = tile(x, y - 69 + shift, 83, 83, 10, pal)
        if index == 0:
            for j in range(6, 79, 5):
                line(*pt(j, 83, 3), *pt(j, 83, 8), edge, 1.3)
                line(*pt(83, j, 3), *pt(83, j, 8), c1, 1.4)
        if index == 1:
            for j in range(10):
                for k in range(j + 1):
                    if mode == "blue" or j - k < 4:
                        face(6 + 7.2 * j, 6 + 7.2 * k, 6, 6, c2)
        if index == 2:
            face(6, 6, 71, 71, c1, edge, 1)
            face(10, 10, 63, 63, c3)
            for j in range(4):
                for k in range(4):
                    col = GOLD if (j, k) in {(1, 2), (2, 1)} else c0 if k == 0 else c2
                    face(12 + 15 * j, 12 + 15 * k, 13.2, 13.2, col)
            for j in (3, 80):
                for k in (3, 80):
                    circle(*pt(j, k), 1.2, edge)
    for d in (0, 1):
        for j in range(16, 72, 6):
            u, v = (83, j) if d else (j, 83)
            line(*pt(u, v, 2), *pt(u, v, 8), edge, 1.1)


def recurrence():
    global plane
    plane = "02 Depth routing"
    # Input at left. The fork after the repeatable pair goes through the
    # remaining groups on the first pass. Both paths can feed ACT or recur.
    centers = [143, 393, 642, 890, 1138, 1528]
    for x1, x2 in [
        (40, 51),
        (232, 301),
        (482, 550),
        (731, 798),
        (979, 1046),
        (1227, 1318),
        (1412, 1436),
        (1617, 1642),
    ]:
        arrow(x1, 262, x2, 262, INK, 4.5, size=13)
    path("M1280 262 V146 Q1280 118 1252 118 H299 Q271 118 271 146 V262", RED, 5)
    tip(271, 253, "down", RED, 18)
    tip(631, 118, "left", RED, 18)
    path("M770 262 V386 Q770 413 797 413 H1253 Q1280 413 1280 386 V262", RED, 5)
    tip(1280, 276, "up", RED, 18)
    tip(1039, 413, "right", RED, 18)
    for x in (271, 770, 1280):
        circle(x, 262, 6.5, PAPER, RED, 3.5)
    for x in (271, 482):
        arrow(x, 281, 301 if x == 271 else 550, 281, RED, 3.5, size=12)
    line(271, 262, 271, 281, RED, 3.5)
    line(731, 281, 770, 281, RED, 3.5)
    # Mixture of depth states before the coda.
    circle(1365, 262, 40, PAPER, INK, 3)
    for j in range(5):
        r = 27 - 4 * j
        path(f"M{1365 - r} 262 a{r} {r} 0 0 1 {2 * r} 0", TEAL, 2.2)
        path(f"M{1365 - r} 262 a{r} {r} 0 0 0 {2 * r} 0", CYAN, 2.2)
    plane = "03 Physical blocks"
    for i, x in enumerate(centers):
        block(x, 261, "blue" if i % 2 == 0 else "teal", i in (0, 5))
    plane = "08 Lettering"
    heading(48, 64, "a", "Recurrent block")
    for x, s, c in [(1112, "First pass", INK), (1352, "Later passes", RED)]:
        arrow(x, 55, x + 54, 55, c, 4)
        text(x + 73, 63, s, 25, c, 600, "start")
    for x, s, c in zip(
        centers, ("Prelude", "SWA", "MLA", "SWA", "MLA", "Coda"), (INK, TEAL, CYAN, TEAL, CYAN, INK)
    ):
        text(x, 368, s, 27, c, 700)
    text(1365, 368, "ACT", 27, INK, 700)
    rect(672, 92, 234, 49, PAPER)
    text(789, 127, "State feedback", 25, RED, 600)


def query(x, y):
    # Dot product and readout. The vertical arrow is a fresh query.
    arrow(x, y - 99, x, y - 39, INK, 3.8)
    circle(x, y, 34, PAPER, INK, 3)
    for k in range(3):
        for j in range(3):
            circle(x + 12 * (k - 1), y + 12 * (j - 1), 4, TEAL if j == k else CYAN)
    arrow(x + 35, y, x + 75, y, INK, 4)
    text(x, y - 118, "Fresh Q", 23, INK, 600)


def memory():
    global plane
    plane = "04 Sliding window"
    heading(48, 545, "b", "Attention state")
    text(74, 637, "SWA", 26, TEAL, 700, "start")
    # Two physical, bounded strips. Faint open slots have fallen out of the window.
    for j in (1, 0):
        yy = 707 + 54 * j
        for i in range(15):
            x = 84 + 30 * i
            if i < 3:
                path(f"M{x} {yy} l18 -17 h24 v28 l-18 17 h-24 z", RULE, 1.8, dash="4 5")
                continue
            edge, body, side = (
                ("#874323", "#F5BD84", "#DB7442") if i == 14 else (TEAL, "#CFEFE5", "#42A298")
            )
            poly([(x, yy), (x + 18, yy - 17), (x + 42, yy - 17), (x + 24, yy)], body, edge, 1.6)
            poly(
                [(x + 24, yy), (x + 42, yy - 17), (x + 42, yy + 11), (x + 24, yy + 28)],
                side,
                edge,
                1.6,
            )
            rect(x, yy, 24, 28, body if j == 0 else side, edge, 1.6)
            for t in (6, 12, 18):
                line(x + t, yy + 7, x + t, yy + 22, edge, 1.1)
        text(61, yy + 22, "V" if j else "K", 22, TEAL, 700)
    path("M180 810 v12 H547 v-12", TEAL, 2.3)
    text(365, 857, "Window tail", 25, TEAL, 600)
    arrow(523, 640, 523, 682, RED, 3.6)
    text(523, 625, "Write", 23, RED, 600)
    path("M551 707 H585 V739 M551 761 H585 V739", TEAL, 3.4)
    circle(585, 739, 5, TEAL)
    arrow(585, 739, 675, 739, TEAL, 3.6)
    text(629, 721, "Read", 22, TEAL, 600)
    query(719, 739)
    plane = "05 Latent memory"
    text(74, 949, "MLA", 26, CYAN, 700, "start")
    # One compact latent per history position. Projection is temporary.
    for j in range(24):
        x = 66 + j * 16
        col = PAL["copper" if j == 23 else "blue"]
        rect(x, 1034, 14, 42, col[0], col[3], 1.3)
        poly([(x, 1034), (x + 27, 1006), (x + 41, 1006), (x + 14, 1034)], col[1], col[3], 1.2)
        for h in range(4):
            fill = col[2] if (j * 7 + h * 3) % 5 <= 2 else col[1]
            rect(x + 2, 1037 + 9 * h, 10, 7, fill)
    poly([(448, 1034), (475, 1006), (475, 1048), (448, 1076)], "#B35128", INK, 1.6)
    arrow(453, 946, 453, 994, RED, 3.6)
    text(453, 931, "Write", 23, RED, 600)
    for j in range(6):
        v = j / 5
        path(
            f"M480 {1028 + v * 34} C532 {1028 + v * 34} 525 {974 + v * 138} 575 {974 + v * 138}",
            "#588AA1" if j in (0, 5) else "#9DBCCA",
            2.3,
        )
    for j in (0, 1):
        y = 970 + 87 * j
        rect(575, y, 73, 61, WHITE, CYAN, 2, 3)
        for v in range(5):
            for k in range(6):
                col = "#6BAACC" if (k * 7 + v * 3 + j * 5) % 7 < 3 else "#D8ECF5"
                rect(580 + 11 * k, y + 5 + 10.5 * v, 9, 8.5, col)
        text(611, y + 40, "V" if j else "K", 26, NAVY, 700)
    text(612, 941, "Expand", 23, CYAN, 600)
    path("M650 1001 H668 V1045 M650 1088 H668 V1045", CYAN, 3)
    arrow(668, 1045, 680, 1045, CYAN, 3, size=11)
    path("M67 1100 v12 H451 v-12", CYAN, 2.3)
    text(260, 1150, "Latent history", 25, CYAN, 600)
    query(719, 1045)


def storage_device(cx, cy):
    # One tiled, file-backed expert store. Contacts, traces and banks are schematic.
    pt, face = tile(cx, cy, 191, 135, 20, "slate")
    face(4, 4, 183, 127, NAVY)
    for j in range(16):
        face(183, 10 + j * 7, 6, 4, GOLD)
    for j in (9, 181):
        for k in (9, 125):
            circle(*pt(j, k), 3.5, PAPER, SUB, 1)
    for j in range(10):
        points = [
            pt(20 + j * 10, 116),
            pt(20 + j * 10, 121 + j * 0.7),
            pt(143 + j * 3, 121 + j * 0.7),
            pt(143 + j * 3, 110),
        ]
        path("M" + " L".join(xy(*p) for p in points), "#5A94A1", 1.1)
    for j in range(3):
        for k in range(2):
            x, y = 15 + j * 42, 18 + k * 50
            face(x, y, 36, 43, "#346077", SUB, 1)
            face(x, y, 36, 43, "#60889A" if (j, k) != (2, 0) else "#F1AE64", NAVY, 1.6, -5)
            for t in range(5):
                line(*pt(x + 6, y + 6 + t * 6.8, -5), *pt(x + 30, y + 6 + t * 6.8, -5), NAVY, 1.2)
    face(145, 51, 26, 34, "#A3D4D6", WHITE)
    for k in range(9):
        face(139 + k * 4, 43, 2, 6, GOLD)
        face(139 + k * 4, 88, 2, 6, GOLD)


def slots(cx, cy):
    # Pages are indexed by expert ID, each with slices for the physical layers.
    pt, face = tile(cx, cy, 157, 104, 16, "slate")
    face(4, 4, 149, 96, INK)
    for i in reversed(range(6)):
        pal = "copper" if i == 3 else "teal" if i < 3 else "blue"
        u, v = pt(10, 8 + i * 15)
        for j in range(3):
            _, draw = tile(u, v - 28 + j * -6, 137, 11, 5, pal)
            if j == 2:
                for h in range(6):
                    draw(3 + h * 22, 1.5, 19, 7, PAL[pal][1 if (i + h) % 2 else 2])
        line(*pt(136, 13 + i * 15), *pt(154, 13 + i * 15), GOLD, 2)
    for i in range(16):
        line(*pt(6 + i * 9, 104, 4), *pt(6 + i * 9, 104, 13), SUB, 1.6)


def paging():
    global plane
    plane = "06 Causal prefetch"
    heading(884, 545, "c", "Expert residency")
    # Inputs to the planner. The MoE chooses the actual expert independently.
    for j, word in enumerate(("Token", "History")):
        y = 640 + 86 * j
        text(883, y + 9, word, 23, INK, 600, "start")
        for i in range(4):
            rect(1000 + 12 * i, y - 15, 9, 30, ("#7597A7", TEAL, CYAN, GOLD)[(i + j) % 4], radius=2)
        path(f"M1055 {y} H1073 Q1088 {y} 1088 {y + (17 if j == 0 else -17)} V683", INK, 2.7)
    arrow(1088, 683, 1122, 683, INK, 3.3)
    for i in (2, 1, 0):
        x, y = 1180, 644 + i * 18
        _, face = tile(x, y - 20, 51, 51, 8, "blue")
        for j in range(4):
            for k in range(4):
                face(5 + j * 10.5, 5 + k * 10.5, 8, 8, TEAL if j + k < 3 else "#7EACC4")
    text(1180, 767, "Planner", 24, INK, 600)
    # Request and payload travel along different paths.
    path(
        "M1143 711 H1126 Q1106 711 1106 731 V816 Q1106 841 1081 841 H1050 Q1028 841 1028 864 V909",
        CYAN,
        3.8,
        dash="8 9",
    )
    tip(1028, 910, "down", CYAN, 16)
    text(980, 823, "Prefetch", 24, CYAN, 600)
    text(1466, 613, "Routed MoE", 25, INK, 600)
    for x in (1400, 1466, 1532):
        line(1466, 651, x, 681, INK, 2.7)
        line(x, 723, 1466, 758, INK, 2.7)
        pal = "copper" if x == 1532 else "teal" if x == 1466 else "slate"
        for j in (2, 1, 0):
            tile(x, 665 + j * 10, 28, 28, 6, pal)
    circle(1466, 647, 7, INK)
    circle(1466, 758, 7, INK)
    arrow(1466, 923, 1466, 775, TEAL, 4.5, size=16)
    # Only a demand miss issues the second read request.
    path(
        "M1373 694 H1345 Q1318 694 1318 721 V824 Q1318 854 1288 854 H1168 Q1140 854 1140 882 V977",
        RED,
        4,
    )
    tip(1140, 977, "down", RED, 15)
    text(1252, 833, "Miss", 24, RED, 600)
    plane = "07 Expert weights"
    storage_device(997, 916)
    slots(1444, 927)
    for off in (-8, 0, 8):
        line(1196, 1011 + off, 1319, 1011 + off, TEAL, 2.6)
    tip(1331, 1011, "right", TEAL, 24)
    for x in (1214, 1243, 1272):
        rect(x, 998, 18, 26, PAPER, TEAL, 2, 2)
        rect(x + 4, 1002, 10, 18, GOLD)
    text(1026, 1150, "SSD", 26, INK, 700)
    text(1466, 1150, "DRAM", 26, INK, 700)


def svg(names, title, description):
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        'stroke-linejoin="round" stroke-linecap="round" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(description)}</desc>',
    ]
    for name in names:
        parts.append('<g id="layer-' + name[:2] + '"><title>' + name[3:] + "</title>")
        parts.extend(groups[name])
        parts.append("</g>")
    return "\n".join(parts) + "\n</svg>\n"


def overview(_cfg):
    global plane, H
    H = 1260
    plane = "01 Paper"
    rect(0, 0, W, H, PAPER)
    for x in range(52, 1650, 24):
        for y in range(97, 1203, 24):
            if y < 443 or y > 573:
                circle(x, y, 1.1, GRID)
    for y in (467, 1212):
        line(45, y, 1635, y, RULE, 1.8)
        for x in (45, 1635):
            line(x, y - 6, x, y + 6, SUB, 1.7)
    line(839, 512, 839, 1177, RULE, 1.8)
    recurrence()
    memory()
    paging()
