"""Worked examples with recall bars: calibration, counting hits, exchange.

  python3 diagram_calpop_v3.py OUT.pdf [OUT.png]
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path  # noqa: E402

W, H = 3.33, 3.50
FS = 8
BLUE, ORANGE_SQ = "#A3BCE6", "#E8B680"
GREEN, ORANGE = "#009E73", "#D55E00"
GREEN_FC, ORANGE_FC = "#e8f5f0", "#fbe9dc"
DARK, GRAY, LINE, TCOL = "#333333", "#888888", "#BBBBBB", "#444444"
LW = 0.8
GE = "\u2265"
LAM = "\u03bb"
ALLOWED = {
    "(a) Calibration", "(b) Counting hits", "(c) Exchange", LAM,
    f"mean {GE} T", "higher score", "lower score", "cache", "cache + X",
    "+1 hit", "T", "A: utility = 0.8", "B: utility = 0.1", "C: utility = 0.5",
    "X: utility = 0.6", "candidate entry", "1.0", "0.9", "0.7",
    "0.6", "0.5", "0.4", "0.3", "0.2", f"next {LAM} fails",
    f"candidates for {LAM} tried from high to low"}

S = 0.32
BW = 0.15
PITCH = 0.22
X0 = 0.66
LABEL_H = 0.125
RAD = 0.04

plt.rcParams.update({
    "font.size": FS, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": LW})


def bar_path(xl, xr, yb, yt):
    r = RAD
    verts = [(xl, yb), (xl, yt + r), (xl, yt), (xl + r, yt), (xr - r, yt),
             (xr, yt), (xr, yt + r), (xr, yb), (xl, yb)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO,
             Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    return Path(verts, codes)


def build():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    def txt(x, y, s, **kw):
        kw.setdefault("ha", "center")
        kw.setdefault("va", "center")
        kw.setdefault("color", DARK)
        kw.setdefault("fontsize", FS)
        return ax.text(x, y, s, zorder=10, **kw)

    def xc(i):
        return X0 + BW / 2 + i * PITCH

    def row(yb, vals, cut, label=None, outlined=None, hit_label=False):
        xend = xc(len(vals) - 1) + BW / 2
        ax.plot([X0 - 0.05, xend + 0.05], [yb, yb], color=LINE, lw=LW,
                zorder=1)
        yt_line = yb - 0.9 * S
        ax.plot([X0 - 0.05, xend + 0.05], [yt_line, yt_line], color=TCOL,
                lw=1.0, ls=(0, (3, 2)), zorder=2)
        txt(xend + 0.07, yt_line, "T", ha="left", fontweight="bold")
        for i, v in enumerate(vals):
            yt = yb - v * S
            ax.add_patch(PathPatch(
                bar_path(xc(i) - BW / 2, xc(i) + BW / 2, yb, yt),
                fc=BLUE if v >= 0.9 else ORANGE_SQ,
                ec=DARK if i == outlined else "none", lw=LW, zorder=3))
            txt(xc(i), yt - 0.07, f"{v:.1f}",
                bbox=dict(fc="white", ec="none", pad=0.3))
        xd = (xc(cut - 1) + xc(cut)) / 2
        ytop = yb - S - LABEL_H - 0.015
        ax.plot([xd, xd], [ytop, yb + 0.05], color=DARK, lw=LW, zorder=4)
        by = ytop - 0.045
        bx0, bx1 = xc(0), xc(cut - 1)
        ax.plot([bx0, bx0, bx1, bx1], [by + 0.04, by, by, by + 0.04],
                color=DARK, lw=LW, zorder=2)
        txt((bx0 + bx1) / 2, by - 0.09, f"mean {GE} T")
        if label:
            txt(0.03, yb - S / 2, label, ha="left")
        if hit_label:
            txt(xend + 0.10, yb - 0.4 * S, "+1 hit", ha="left")
        return xd

    # (a) calibration
    ya = 0.85
    txt(0.03, 0.08, "(a) Calibration", ha="left", fontweight="bold")
    # every cut up to lambda passes, so the walk from the strictest candidate reaches lambda
    xd = row(ya, [1.0, 1.0, 1.0, 0.7, 0.6, 0.9, 0.5, 0.4, 0.3, 0.2], 4)
    txt(xd, ya + 0.15, LAM)
    txt(W - 0.04, 0.08, f"candidates for {LAM} tried from high to low", ha="right",
        color=GRAY, fontsize=7)
    # the next candidate admits one more query and fails, so the walk stops at lambda
    xn = xd + PITCH
    ytop_a = ya - S - LABEL_H - 0.015
    ax.plot([xn, xn], [ytop_a, ya + 0.05], color=ORANGE, lw=LW, ls=(0, (3, 2)), zorder=4)
    txt(xn + 0.06, ytop_a - 0.135, f"next {LAM} fails", ha="left", color=ORANGE)
    txt(X0 - 0.05, ya + 0.15, "higher score", ha="left", color=GRAY)
    txt(xc(9) + BW / 2 + 0.05, ya + 0.15, "lower score", ha="right",
        color=GRAY)

    # (b) counting hits
    txt(0.03, 1.17, "(b) Counting hits", ha="left", fontweight="bold")
    row(1.915, [1.0, 1.0, 1.0, 0.9, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2], 5, "cache")
    row(2.635, [1.0, 1.0, 1.0, 1.0, 0.9, 0.7, 0.6, 0.4, 0.3, 0.2], 6,
        "cache + X", outlined=3, hit_label=True)

    # (c) exchange
    txt(0.03, 2.82, "(c) Exchange", ha="left", fontweight="bold")
    y0, y1 = 3.24, 3.42
    # wide enough for 'A: utility = 0.8' at the figure's font size, three across
    sw = 0.93
    fx0 = 0.42
    sx = [fx0 + 0.04 + i * sw for i in range(3)]
    ym = (y0 + y1) / 2
    txt(0.03, ym, "cache", ha="left")
    ax.add_patch(Rectangle((fx0, y0 - 0.04), 3 * sw + 0.08, y1 - y0 + 0.08,
                           ec=LINE, fc="#f6f6f6", lw=LW, zorder=1))
    for xl, s, ok in zip(sx, ["A: utility = 0.8", "B: utility = 0.1", "C: utility = 0.5"], [1, 0, 1]):
        ax.add_patch(Rectangle((xl + 0.02, y0), sw - 0.04, y1 - y0, lw=LW,
                               ec=GREEN if ok else ORANGE,
                               fc=GREEN_FC if ok else ORANGE_FC, zorder=3))
        txt(xl + sw / 2, ym, s)
    bl = sx[1] + 0.02
    for ya_, yb_ in [(y0, y1), (y1, y0)]:
        ax.plot([bl + 0.02, bl + sw - 0.06], [ya_, yb_], color=ORANGE, lw=LW,
                zorder=4)
    bc = sx[1] + sw / 2
    ax.add_patch(Rectangle((bc - sw / 2 + 0.02, 2.93), sw - 0.04, y1 - y0,
                           ec=GRAY, fc="white", lw=LW, ls="--", zorder=3))
    txt(bc, 2.93 + (y1 - y0) / 2, "X: utility = 0.6")
    txt(0.03, 2.93 + (y1 - y0) / 2, "candidate entry", ha="left")
    ax.add_patch(FancyArrowPatch((bc, 2.93 + y1 - y0), (bc, y0),
                                 arrowstyle="->", mutation_scale=6, lw=LW,
                                 color=DARK, shrinkA=0, shrinkB=0, zorder=5))
    return fig, ax


def check(fig, ax):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bad = [t.get_text() for t in ax.texts if t.get_text() not in ALLOWED]
    print("text outside allowed set:", bad or "none")
    inv = ax.transData.inverted()
    boxes = []
    for t in ax.texts:
        e = t.get_window_extent(r)
        (x0, y1), (x1, y0) = inv.transform([e.p0, e.p1])
        boxes.append((t.get_text(), x0, min(y0, y1), x1, max(y0, y1)))
        if x0 < 0 or x1 > W or min(y0, y1) < 0 or max(y0, y1) > H:
            print("clipped:", t.get_text())
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a[1] < b[3] and b[1] < a[3] and a[2] < b[4] and b[2] < a[4]:
                print("text overlap:", a[0], "|", b[0])


def arithmetic():
    rows = {
        "a": ([1.0, 1.0, 1.0, 0.7, 0.6], 4),
        "b cache": ([1.0, 1.0, 1.0, 0.9, 0.7, 0.6], 5),
        "b cache+X": ([1.0, 1.0, 1.0, 1.0, 0.9, 0.7, 0.6], 6)}
    for k, (v, n) in rows.items():
        left, more = sum(v[:n]) / n, sum(v[:n + 1]) / (n + 1)
        print(k, round(left, 3), round(more, 3), left >= 0.9 > more)
    v, n = rows["a"]
    print("a: every cut up to lambda passes:", all(sum(v[:i]) / i >= 0.9 for i in range(1, n + 1)))


if __name__ == "__main__":
    arithmetic()
    fig, ax = build()
    check(fig, ax)
    fig.savefig(sys.argv[1])
    if len(sys.argv) > 2:
        fig.savefig(sys.argv[2], dpi=300)
