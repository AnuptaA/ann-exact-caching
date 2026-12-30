"""Plot style and layout helpers (same sizes, colors, names as the paper figure set)."""
from pathlib import Path

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator  # noqa: E402

FULL, COL = 7.0, 3.35
T, TOL = 0.9, 0.01
plt.rcParams.update({
    "font.size": 7.0, "axes.titlesize": 7.2, "axes.labelsize": 7.0, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "legend.fontsize": 6.8, "lines.linewidth": 1.1, "lines.markersize": 3.4, "axes.linewidth": 0.5, "grid.linewidth": 0.35,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5, "axes.titlepad": 2.5, "axes.labelpad": 1.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "legend.handlelength": 1.8, "legend.columnspacing": 1.2, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2})
SYS = {"recal": ("ReCal", "#D55E00", "o", 1.6), "aker": ("Aker", "#0072B2", "D", 1.0),
       "prox": ("Proximity+", "#56B4E9", "v", 1.0), "qvcache": ("QVCache", "#009E73", "s", 1.0)}


def pct(b):
    return f"{100 * float(b):g}%"


def handle(key, marker=True, **kw):
    lab, col, mk, lw = SYS[key]
    return Line2D([], [], color=col, marker=mk if marker else None, lw=lw, ms=3.6, label=lab, **kw)


HOLLOW = dict(color="0.3", marker="o", ls="none", ms=3.4, mfc="white", label="hollow: recall of hits below the target")
XCACHE = "cache size (share of the database)"


def legend_top(fig, handles, ncol=None, gap_pt=2.5, row_gap_pt=0.0):
    """the legend above all panels, as one or more centered rows (handles, or a list of rows of handles, the top row first); the
    lowest row sits gap_pt above the highest panel title or tick label (measured after layout), so that it never covers a title,
    and a row wider than the figure is split in two (ncol, if given, is the most entries per row)"""
    rows = [list(r) for r in handles] if handles and isinstance(handles[0], (list, tuple)) else [list(handles)]
    if ncol:
        rows = [r[i:i + ncol] for r in rows for i in range(0, len(r), ncol)]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    axs = [ax for ax in fig.axes if ax.get_visible()]
    inv = fig.transFigure.inverted()
    top = max(inv.transform((0, ax.get_tightbbox(r).y1))[1] for ax in axs)
    xc = (min(ax.get_position().x0 for ax in axs) + max(ax.get_position().x1 for ax in axs)) / 2
    pt = 1 / 72 / fig.get_figheight()
    y = top + gap_pt * pt
    todo = rows[::-1]                           # bottom row first
    while todo:
        row = todo.pop(0)
        leg = fig.legend(handles=row, loc="lower center", bbox_to_anchor=(xc, y), ncol=len(row), frameon=False, borderaxespad=0.0)
        fig.canvas.draw()
        bb = inv.transform(leg.get_window_extent(r))
        if bb[1][0] - bb[0][0] > 1.0 and len(row) > 1:
            leg.remove()
            h = (len(row) + 1) // 2
            todo = [row[h:], row[:h]] + todo
            continue
        y = bb[1][1] + row_gap_pt * pt


def fig_xlabel(fig, text, row, gap_pt=1.5):
    """one x label centered under a row of panels, just below their lowest tick label"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    row = [ax for ax in np.ravel(row) if ax.get_visible()]
    bottom = min(inv.transform((0, ax.get_tightbbox(r).y0))[1] for ax in row)
    x = (min(ax.get_position().x0 for ax in row) + max(ax.get_position().x1 for ax in row)) / 2
    fig.text(x, bottom - gap_pt / 72 / fig.get_figheight(), text, ha="center", va="top", fontsize=plt.rcParams["axes.labelsize"])


def style_ax(ax, title=None):
    ax.grid(alpha=0.3)
    if title:
        ax.set_title(title, loc="left", fontweight="bold")


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"eval_{name}.pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(out / f"eval_{name}.png", bbox_inches="tight", pad_inches=0.015, dpi=220)
    plt.close(fig)
    print(f"wrote {out / f'eval_{name}.pdf'}", flush=True)


# tick values in the order they are tried: round values first, finer ones only where they do not crowd the axis
TICK_PRIORITY = (1, 10, 100, 1000, 2, 20, 200, 2000, 5, 50, 500, 5000, 0.5, 3, 30, 300, 3000, 1.5, 15, 150, 0.2, 0.3, 4, 40, 400,
                 1.25, 0.8, 0.7, 0.9, 1.1, 6, 60, 600, 8, 80, 800, 0.6, 0.4)


def log_ticks(ax, lo, hi, suffix="x", min_pt=9.0):
    """log axis from lo to hi, with ticks from TICK_PRIORITY at least min_pt apart (so that their labels never overlap)"""
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    fig = ax.figure
    height_pt = ax.get_position().height * fig.get_figheight() * 72
    span = np.log(hi) - np.log(lo)
    tk = []
    for t in TICK_PRIORITY:
        if lo <= t <= hi and all(abs(np.log(t) - np.log(c)) / span * height_pt >= min_pt for c in tk):
            tk.append(t)
    tk.sort()
    ax.yaxis.set_major_locator(FixedLocator(tk))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}{suffix}" for t in tk]))
    ax.yaxis.set_minor_locator(NullLocator())


def cat_x(ax, labels):
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.3, len(labels) - 0.7)



SHORT = {"spacev-aker-0.6": "SPACEV 0.6", "spacev-aker-0.99": "SPACEV 0.99", "rc-diffusiondb": "LAION",
         "triviaqa-ip-0.6": "TriviaQA 0.6", "triviaqa-ip-0.99": "TriviaQA 0.99", "medrag-ip-100k": "MedRAG"}


def write_csv(out, name, header, rows):
    import csv
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"eval_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
