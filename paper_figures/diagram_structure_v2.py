"""Cache-structure diagram (Overview), one column wide.

  python3 diagram_structure_v2.py OUT.pdf [OUT.png]
"""
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path  # noqa: E402

W, H = 3.33, 2.2
FS = 8
BLUE, GREEN, GRAY, DARK = "#0072B2", "#009E73", "#B8B8B8", "#444444"
LW = 0.8
BALL_FC = (0.0, 0.62, 0.451, 0.18)
SEG1_FC = "#9edbca"
SEG2_FC = "#d1eee6"
SHELL_FC = "#cfe3f1"

plt.rcParams.update({
    "font.size": FS, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans", "axes.linewidth": LW})


def brace(ax, x0, x1, y_top, depth):
    xm, ym, yb, r = (x0 + x1) / 2, y_top - depth / 2, y_top - depth, depth / 2
    verts = [
        (x0, y_top), (x0, ym), (x0 + r, ym), (xm - r, ym), (xm, ym), (xm, yb),
        (xm, ym), (xm + r, ym), (x1 - r, ym), (x1, ym), (x1, y_top)]
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3,
             Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3]
    ax.add_patch(PathPatch(Path(verts, codes), fc="none", ec=DARK, lw=LW))
    return xm, yb


def polar(c, r, deg):
    a = np.deg2rad(deg)
    return np.array([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])


def build():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    texts = []

    def label(x, y, s, **kw):
        kw.setdefault("ha", "center")
        kw.setdefault("va", "center")
        texts.append(ax.text(x, y, s, fontsize=FS, zorder=10, **kw))

    # answer list bar
    bx0, bx1, by0, bh = 0.06, W - 0.06, 1.80, 0.22
    bw = bx1 - bx0
    d1, d2 = bx0 + 0.20 * bw, bx0 + 0.55 * bw
    for xa, xb, fc in [(bx0, d1, SEG1_FC), (d1, d2, SEG2_FC), (d2, bx1, SHELL_FC)]:
        ax.add_patch(Rectangle((xa, by0), xb - xa, bh, fc=fc, ec="none", zorder=1))
    ax.add_patch(Rectangle((bx0, by0), bw, bh, fc="none", ec=DARK, lw=LW, zorder=3))
    for xd in (d1, d2):
        ax.plot([xd, xd], [by0, by0 + bh], c=DARK, lw=LW, zorder=3)
    ym = by0 + bh / 2
    label((bx0 + d1) / 2, ym, "top $K$")
    label(d2, by0 + bh + 0.09, "$K' = 5$")
    label(bx1, by0 + bh + 0.09, "$R = 20$", ha="right")
    # the R - K' = 15 shell vectors: 3 spread-out squares (the shell sample, as kept by each
    # entry below) and 12 gray dots
    xs = np.linspace(d2 + 0.2, bx1 - 0.2, 15)
    for i, x in enumerate(xs):
        if i in (2, 7, 12):
            ax.scatter(x, ym, s=9, c=BLUE, marker="s", linewidths=0, zorder=4)
        else:
            ax.scatter(x, ym, s=7, c=GRAY, marker="o", linewidths=0, zorder=4)
    # braces
    depth = 0.09
    xm1, yb = brace(ax, bx0 + 0.01, d2 - 0.01, by0 - 0.04, depth)
    xm2, _ = brace(ax, d2 + 0.01, bx1 - 0.01, by0 - 0.04, depth)
    label(xm1, yb - 0.075, "ball", color=GREEN)
    label(xm2, yb - 0.075, "shell", color=BLUE)

    # two balls, centered on the figure
    r, cy = 0.38, 0.985
    mid = W / 2
    cl = np.array([mid - 0.275, cy])
    cr = np.array([mid + 0.275, cy])
    for c in (cl, cr):
        ax.add_patch(Circle(c, r, fc=BALL_FC, ec=GREEN, lw=LW, zorder=2))
        ax.add_patch(Circle(c, 1.3 * r, fc="none", ec=BLUE, lw=LW, ls=(0, (1.5, 2)), zorder=2))
        ax.scatter(*c, marker="+", s=26, c=GREEN, linewidths=LW, zorder=6)
    for ang in (75, 120, 165):
        ax.scatter(*polar(cl, 1.15 * r, ang), s=9, c=BLUE, marker="s", linewidths=0, zorder=5)
    for ang in (105, 60, 15):
        ax.scatter(*polar(cr, 1.15 * r, ang), s=9, c=BLUE, marker="s", linewidths=0, zorder=5)

    # cached vectors dots (offsets from ball centers) and the rectangle each points to
    dots = [
        (cl + [-0.25, -0.10], 0), (cl + [-0.16, -0.20], 1), (cl + [0.15, 0.20], 2),
        (cl + [0.23, 0.12], 3), (cl + [0.32, -0.12], 4),
        (cr + [0.04, -0.22], 5), (cr + [0.25, -0.05], 6), (cr + [0.14, 0.20], 7)]
    dot_edge = "#00624a"
    for p, _ in dots:
        ax.scatter(*p, s=14, c=GREEN, edgecolors=dot_edge, linewidths=0.6, zorder=5)

    # the recall model, which the cache also keeps (Section 4), in the free space right of the balls
    mx, mw, mh = W - 0.42, 0.66, 0.36
    ax.add_patch(FancyBboxPatch((mx - mw / 2 + 0.03, cy - mh / 2 + 0.03), mw - 0.06, mh - 0.06,
                                boxstyle="round,pad=0.03,rounding_size=0.05", fc="#e8f5f0", ec=GREEN,
                                lw=LW, zorder=3))
    label(mx, cy, "recall\nmodel")

    # cached vectors strip, centered under the balls
    rw, rh, gap, pad = 0.24, 0.16, 0.10, 0.08
    strip_w = 2 * pad + 8 * rw + 7 * gap
    sx0, sy0 = mid - strip_w / 2, 0.17
    xc = [sx0 + pad + rw / 2 + i * (rw + gap) for i in range(8)]
    strip_h = rh + 2 * 0.05
    ax.add_patch(Rectangle((sx0, sy0), strip_w, strip_h, fc="white", ec=DARK, lw=LW, zorder=1))
    ry = sy0 + 0.05
    for x in xc:
        ax.add_patch(Rectangle((x - rw / 2, ry), rw, rh, fc=GREEN, alpha=0.85, ec="none", zorder=3))
    label(mid, sy0 - 0.09, "cached vectors")

    # one arrow per distinct vector, from its dot to its rectangle
    top = ry + rh
    kw = dict(arrowstyle="-|>", mutation_scale=4.5, shrinkA=3.2, shrinkB=0, lw=LW,
              color=GREEN, zorder=4)
    for p, j in dots:
        ax.add_patch(FancyArrowPatch(tuple(p), (xc[j], top), **kw))
    return fig, texts


def check_overlaps(fig, texts):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(rend) for t in texts]
    bad = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                bad.append((texts[i].get_text(), texts[j].get_text()))
    fb = fig.bbox
    clipped = [t.get_text() for t, b in zip(texts, boxes)
               if b.x0 < fb.x0 or b.x1 > fb.x1 or b.y0 < fb.y0 or b.y1 > fb.y1]
    return bad, clipped


if __name__ == "__main__":
    fig, texts = build()
    bad, clipped = check_overlaps(fig, texts)
    print("text overlaps:", bad, "clipped:", clipped)
    fig.savefig(sys.argv[1])
    if len(sys.argv) > 2:
        fig.savefig(sys.argv[2], dpi=300)
