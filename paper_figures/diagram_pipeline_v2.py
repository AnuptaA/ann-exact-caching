"""ReCal pipeline diagram (Overview), one column wide.

  python3 diagram_pipeline_v2.py OUT.pdf [OUT.png]
"""
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

W = 3.33
FS = 8
BFS = 7
GREEN, ORANGE, DARK, FRAME = "#009E73", "#D55E00", "#444444", "#AAAAAA"
GREEN_FC, ORANGE_FC = "#e8f5f0", "#fbe9dc"
LW = 0.8

plt.rcParams.update({
    "font.size": FS, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans", "axes.linewidth": LW})

# vertical layout, measured from the top of the figure
TOP = 0.03
BH = 0.26
FX0, FX1 = 0.03, W - 0.03
BW = 0.96
COLS = [FX0 + 0.07 + BW / 2 + i * ((FX1 - FX0 - 0.14 - BW) / 2) for i in range(3)]
T_FRAME = TOP + 0.06
R1 = T_FRAME + 0.09 + BH / 2
R2 = R1 + BH + 0.10
R3 = R2 + BH / 2 + 0.10 + 0.17
DIA_H, DIA_W = 0.34, 0.76
R4 = R3 + DIA_H / 2 + 0.15 + BH / 2
T_BOT = R4 + BH / 2 + 0.04
GAP = 0.15
B_FRAME = T_BOT + GAP
B1 = B_FRAME + 0.09 + BH / 2
B2 = B1 + BH + 0.09
B_END = B2 + BH / 2 + 0.04
H = B_END + TOP


def build():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    texts = []
    boxes = []

    def txt(x, y, s, **kw):
        kw.setdefault("ha", "center")
        kw.setdefault("va", "center")
        kw.setdefault("fontsize", BFS)
        t = ax.text(x, y, s, zorder=10, linespacing=1.12, **kw)
        texts.append(t)
        return t

    def box(x, y, s, kind="cache", w=BW, h=BH, dashed=False):
        ec, fc = {"cache": (GREEN, GREEN_FC), "backend": (ORANGE, ORANGE_FC),
                  "query": ("#888888", "white")}[kind]
        ax.add_patch(FancyBboxPatch((x - w / 2 + 0.03, y - h / 2 + 0.03), w - 0.06, h - 0.06,
                                    boxstyle="round,pad=0.03,rounding_size=0.05", fc=fc, ec=ec,
                                    lw=LW, ls=(0, (3, 2)) if dashed else "-", zorder=3))
        t = txt(x, y, s)
        boxes.append((t, w))

    def arrow(p, q, color=DARK, dashed=False):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=5, shrinkA=0.4, shrinkB=0.4,
                                     lw=LW, color=color, ls=(0, (3, 2)) if dashed else "-", zorder=4))

    def frame(y0, y1, name):
        ax.add_patch(Rectangle((FX0, y0), FX1 - FX0, y1 - y0, fc="none", ec=FRAME, lw=LW,
                               ls=(0, (3, 2)), zorder=1))
        t = ax.text(FX0 + 0.08, y0, name, fontsize=FS, fontweight="bold", ha="left", va="center",
                    zorder=10, bbox=dict(fc="white", ec="none", pad=0.8))
        texts.append(t)

    frame(T_FRAME, T_BOT, "every query")
    frame(B_FRAME, B_END - 0.0, "every batch")

    c1, c2, c3 = COLS
    # top frame
    box(c1, R1, "fit")
    box(c2, R1, "query $q$", "query")
    box(c3, R1, "missing\nvectors")
    box(c2, R2, "recall model:\nscore $s$")
    arrow((c2 - BW / 2, R1), (c1 + BW / 2, R1))
    arrow((c2 + BW / 2, R1), (c3 - BW / 2, R1))
    # both features feed the recall model
    for cx, sign in ((c1, -1), (c3, 1)):
        ax.plot([cx, cx], [R1 + BH / 2, R2], color=DARK, lw=LW, zorder=4, solid_capstyle="butt")
        arrow((cx, R2), (c2 + sign * BW / 2, R2))
    # diamond
    arrow((c2, R2 + BH / 2), (c2, R3 - DIA_H / 2))
    ax.add_patch(Polygon([(c2, R3 - DIA_H / 2), (c2 + DIA_W / 2, R3), (c2, R3 + DIA_H / 2),
                          (c2 - DIA_W / 2, R3)], closed=True, fc=GREEN_FC, ec=GREEN, lw=LW, zorder=3))
    txt(c2, R3, "$s\\ \\geq\\ \\lambda$?")
    box(c1, R3, "serve from\ncache")
    box(c3, R3, "miss: ask\nbackend", "backend")
    arrow((c2 - DIA_W / 2, R3), (c1 + BW / 2, R3))
    arrow((c2 + DIA_W / 2, R3), (c3 - BW / 2, R3))
    txt((c2 - DIA_W / 2 + c1 + BW / 2) / 2, R3 - 0.075, "yes")
    txt((c2 + DIA_W / 2 + c3 - BW / 2) / 2, R3 - 0.075, "no")
    # audit
    box(c1, R4, "audit: ask\nbackend", "backend", dashed=True)
    arrow((c1, R3 + BH / 2), (c1, R4 - BH / 2), ORANGE, True)
    txt(c1 + 0.06, (R3 + BH / 2 + R4 - BH / 2) / 2, "random share $\\alpha$ of hits", ha="left", fontsize=6.5, color=ORANGE)
    # arrows into the bottom frame
    arrow((c3, R3 + BH / 2), (c3, B_FRAME), DARK)
    ax_x = c1 + BW / 2 - 0.1
    arrow((ax_x, R4 + BH / 2), (ax_x, B_FRAME), ORANGE, True)

    # bottom frame
    for cx, top, bot in [(c1, "recall\nmeasurements", "new $\\lambda$"),
                         (c2, "misses", "exchange entries"),
                         (c3, "audits", "debt: increase\n$\\lambda$ or pause")]:
        box(cx, B1, top)
        box(cx, B2, bot)
        arrow((cx, B1 + BH / 2), (cx, B2 - BH / 2))
    return fig, ax, texts, boxes


def check(fig, ax, texts, boxes):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()

    def ext(t):
        b = t.get_window_extent(rend)
        (x0, y0), (x1, y1) = inv.transform([(b.x0, b.y0), (b.x1, b.y1)])
        return x0, min(y0, y1), x1, max(y0, y1)

    bad = []
    ex = [ext(t) for t in texts]
    for i in range(len(ex)):
        for j in range(i + 1, len(ex)):
            a, b = ex[i], ex[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                bad.append((texts[i].get_text(), texts[j].get_text()))
    for t, w in boxes:
        x0, _, x1, _ = ext(t)
        if x1 - x0 > w - 0.1:
            bad.append((t.get_text(), "wider than box", round(x1 - x0, 3), w))
    return bad


if __name__ == "__main__":
    fig, ax, texts, boxes = build()
    print("height", round(H, 3), "problems:", check(fig, ax, texts, boxes))
    fig.savefig(sys.argv[1])
    if len(sys.argv) > 2:
        fig.savefig(sys.argv[2], dpi=300)
