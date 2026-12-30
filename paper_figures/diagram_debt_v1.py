"""Debt diagram (illustrative example of the pause after a shift), one column wide.

  python3 diagram_debt_v1.py OUT.pdf [OUT.png]

Panel (a): the recall of each query (hits in green, paused queries in orange), the target T and
the mean recall over all queries since the shift. Panel (b): the debt not yet repaid and the debt
limit B. The pause is shaded in both panels.
"""
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

W, H = 3.33, 2.21
FS = 8
BLUE, ORANGE, GREEN, GRAY = "#0072B2", "#D55E00", "#009E73", "#B8B8B8"
DARK = "#444444"
LW = 0.8
LW_Q = 1.5  # per-query lines, wider than the mean line so both show where they coincide
PAUSE_FC = (0.835, 0.369, 0.0, 0.10)

plt.rcParams.update({
    "font.size": FS, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans", "axes.linewidth": LW})

# ---------------- the example
T = 0.9           # recall target
B = 30.0          # debt limit
R_BEFORE = 0.92   # recall of hits before the shift and after the pause
R_SHIFT = 0.6     # recall of hits after the shift
R_PAUSED = 1.0    # recall of a paused query (answered by the backend)
X0, X1 = -60, 460
P0 = round(B / (T - R_SHIFT))               # 100 hits fill the debt
P1 = P0 + round(B / (R_PAUSED - T))         # 300 paused queries repay it
assert (P0, P1) == (100, 400)

# layout (inches)
LEFT, RIGHT = 0.45, 0.06
B_BOT, B_H = 0.40, 0.70
GAP = 0.07
A_H = 0.84
LEG_Y = B_BOT + B_H + GAP + A_H + 0.025


def recall_of(n):
    """Recall of query n (n = 1 is the first query after the shift)."""
    if n <= 0 or n > P1:
        return R_BEFORE
    return R_SHIFT if n <= P0 else R_PAUSED


def build():
    fig = plt.figure(figsize=(W, H))
    aw = (W - LEFT - RIGHT) / W
    ax_b = fig.add_axes([LEFT / W, B_BOT / H, aw, B_H / H])
    ax_a = fig.add_axes([LEFT / W, (B_BOT + B_H + GAP) / H, aw, A_H / H], sharex=ax_b)
    texts = []
    lines = []

    def text(ax, *a, **k):
        t = ax.annotate(*a, fontsize=FS, zorder=10, **k)
        texts.append(t)
        return t

    def line(ax, xs, ys, **k):
        k.setdefault("solid_capstyle", "round")
        (ln,) = ax.plot(xs, ys, **k)
        lines.append(ln)
        return ln

    for ax in (ax_a, ax_b):
        ax.axvspan(P0, P1, fc=PAUSE_FC, ec="none", zorder=0)
        ax.axvline(0, c=DARK, lw=LW, ls=":", zorder=1)
        ax.set_xlim(X0, X1)

    # ---------------- (a) recall
    ax = ax_a
    ax.axhline(T, c=GRAY, lw=LW, ls="--", zorder=1)
    line(ax, [X0 - 10, 0, 0, P0], [R_BEFORE, R_BEFORE, R_SHIFT, R_SHIFT], c=GREEN, lw=LW_Q, zorder=3)
    line(ax, [P0, P0, P1], [R_SHIFT, R_PAUSED, R_PAUSED], c=ORANGE, lw=LW_Q, zorder=3)
    line(ax, [P1, P1, X1 + 10], [R_PAUSED, R_BEFORE, R_BEFORE], c=GREEN, lw=LW_Q, zorder=3)
    n = np.arange(1, X1 + 1)
    mean = np.cumsum([recall_of(i) for i in n]) / n
    assert abs(mean[P1 - 1] - T) < 1e-12 and mean[P1:].min() >= T - 1e-12
    line(ax, np.r_[0, n], np.r_[R_SHIFT, mean], c=DARK, lw=LW, zorder=4)
    ax.set_ylim(0.5, 1.05)
    ax.set_yticks([0.6, 0.8, 1.0])
    ax.set_ylabel("recall")
    ax.tick_params(labelbottom=False)
    text(ax, "(a)", xy=(0, 1), xycoords="axes fraction", xytext=(3, -2),
         textcoords="offset points", ha="left", va="top")
    text(ax, "shift", xy=(0, 1), xycoords=("data", "axes fraction"), xytext=(3, -2),
         textcoords="offset points", ha="left", va="top")
    text(ax, "$T$", xy=(X0 / 2, T), xytext=(0, -2), textcoords="offset points",
         ha="center", va="top")
    text(ax, "pause", xy=((P0 + P1) / 2, 0.57), ha="center", va="center")

    # ---------------- (b) debt
    ax = ax_b
    ax.axhline(B, c=GRAY, lw=LW, ls="--", zorder=1)
    line(ax, [X0 - 10, 0, P0], [0, 0, B], c=GREEN, lw=LW_Q, zorder=3)
    line(ax, [P0, P1], [B, 0], c=ORANGE, lw=LW_Q, zorder=3)
    line(ax, [P1, X1 + 10], [0, 0], c=GREEN, lw=LW_Q, zorder=3)
    ax.set_ylim(-2, 40)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_ylabel("debt")
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_xlabel("queries since the shift")
    text(ax, "(b)", xy=(0, 1), xycoords="axes fraction", xytext=(3, -2),
         textcoords="offset points", ha="left", va="top")
    text(ax, "debt limit", xy=(X1, B), xytext=(-3, 2), textcoords="offset points",
         ha="right", va="bottom")
    fig.align_ylabels([ax_a, ax_b])

    # ---------------- legend above the panels
    items = [(Line2D([], [], c=GREEN, lw=LW_Q), "hits"),
             (Line2D([], [], c=ORANGE, lw=LW_Q), "paused queries"),
             (Line2D([], [], c=DARK, lw=LW), "mean since the shift")]
    leg = fig.legend(handles=[h for h, _ in items], labels=[s for _, s in items],
                     loc="lower center", ncol=3, fontsize=FS, frameon=False,
                     handlelength=1.5, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.0, borderpad=0.2,
                     bbox_to_anchor=(0.5, LEG_Y / H))
    return fig, (ax_a, ax_b), texts, lines, leg


def check(fig, axes, texts, lines, leg, pad=1.0):
    """Text-text overlaps, text on drawn lines (pad in points), and clipping at the figure edge."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    p = pad * fig.dpi / 72
    named = [(t.get_text(), t.get_window_extent(rend)) for t in texts]
    for ax in axes:
        for t in ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label, ax.yaxis.label]:
            if t.get_visible() and t.get_text():
                named.append((t.get_text(), t.get_window_extent(rend)))
    named += [(t.get_text(), t.get_window_extent(rend)) for t in leg.get_texts()]
    bad = []
    for i in range(len(named)):
        for j in range(i + 1, len(named)):
            a, b = named[i][1], named[j][1]
            if a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1:
                bad.append((named[i][0], named[j][0]))
    # every drawn line, densely sampled in display coordinates
    segs = list(lines)
    for ax in axes:
        segs += [ln for ln in ax.get_lines() if ln not in lines]
    for t in texts:
        bb = t.get_window_extent(rend)
        ax = t.axes
        for ln in segs:
            if ln.axes is not ax:
                continue
            xy = ln.get_transform().transform(ln.get_xydata())
            for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
                s = np.linspace(0, 1, 400)
                px, py = x0 + s * (x1 - x0), y0 + s * (y1 - y0)
                ab = ax.get_window_extent(rend)
                inside = (px >= ab.x0) & (px <= ab.x1) & (py >= ab.y0) & (py <= ab.y1)
                hw = ln.get_linewidth() / 2 * fig.dpi / 72
                hit = inside & (px > bb.x0 - p - hw) & (px < bb.x1 + p + hw) \
                    & (py > bb.y0 - p - hw) & (py < bb.y1 + p + hw)
                if hit.any():
                    bad.append((t.get_text(), f"line {ln.get_color()} {ln.get_linestyle()}"))
                    break
    fb = fig.bbox
    clipped = [s for s, b in named + [("legend", leg.get_window_extent(rend))]
               if b.x0 < fb.x0 or b.x1 > fb.x1 or b.y0 < fb.y0 or b.y1 > fb.y1]
    return bad, clipped


if __name__ == "__main__":
    fig, axes, texts, lines, leg = build()
    bad, clipped = check(fig, axes, texts, lines, leg)
    print("problems:", bad, clipped)
    fig.savefig(sys.argv[1])
    if len(sys.argv) > 2:
        fig.savefig(sys.argv[2], dpi=200)
