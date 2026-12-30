"""Shared setup for the preview figures: data modules, style, exact-width saving."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_v2  # noqa: E402

sys.modules["data"] = data_v2
import drift_v2  # noqa: E402

sys.modules["drift"] = drift_v2
import numpy as np  # noqa: E402
import data as D  # noqa: E402,F401
import figstyle  # noqa: E402
from figstyle import plt, Line2D, T, TOL, pct  # noqa: E402,F401

OUT = HERE / "out"
MIN_PT = 8.0
LABEL_PT = 9.0
NAMEMAP = {"F1a-hitrate": "eval-hitrate", "F2-latency-throughput": "eval-system", "F3-memory-split": "eval-split",
           "F4-workload-shift": "eval-drift", "F5-data-updates": "eval-updates", "F6a-database-size": "eval-scaling",
           "F7a-ablation": "eval-ablation", "F8b-recall-target-K": "eval-tk", "F9-robustness": "eval-robustness"}
COL_IN, FULL_IN = 3.33, 7.00
XMEM = "memory budget (% of database)"
ORDER = [("SPACEV 0.6", "spacev-aker-0.6", "spacev"), ("SPACEV 0.99", "spacev-aker-0.99", "spacev"),
         ("TriviaQA 0.6", "triviaqa-ip-0.6", "triviaqa"), ("TriviaQA 0.99", "triviaqa-ip-0.99", "triviaqa"),
         ("LAION", "rc-diffusiondb", "laion"), ("MedRAG", "medrag-ip-100k", "medrag")]
NAME = {c: n for n, c, _ in ORDER}
# key: (label, color, marker, linestyle, linewidth)
PS = {"recal": ("ReCal", "#D55E00", "o", "-", 1.8), "aker": ("Aker", "#0072B2", "D", "-", 1.1),
      "prox": ("Proximity+", "#CC79A7", "^", "--", 1.1), "qvcache": ("QVCache", "#009E73", "s", "-.", 1.1)}
NODE = ("node cache, same memory budget", "#7f7f7f", "P", "-", 1.0)
SYSKEYS = ("recal", "aker", "prox", "qvcache")

plt.rcParams.update({"font.size": MIN_PT, "axes.titlesize": MIN_PT, "axes.labelsize": LABEL_PT, "xtick.labelsize": MIN_PT,
                     "ytick.labelsize": MIN_PT, "legend.fontsize": MIN_PT})


def h(key, marker=True, label=None, **kw):
    lab, col, mk, ls, lw = PS[key]
    return Line2D([], [], color=col, marker=mk if marker else None, ls=ls, lw=lw, ms=4, label=label or lab, **kw)


def target_line(ax, y=T):
    ax.axhline(y, color="black", lw=0.8, ls="-", zorder=1)


def fix_fonts(fig):
    labels = {id(ax.xaxis.label) for ax in fig.axes} | {id(ax.yaxis.label) for ax in fig.axes}
    for t in fig.findobj(plt.Text):
        if not t.get_text().strip():
            continue
        floor = LABEL_PT if id(t) in labels else MIN_PT
        if t.get_fontsize() < floor:
            t.set_fontsize(floor)


def min_fontsize(fig):
    sizes = [t.get_fontsize() for t in fig.findobj(plt.Text) if t.get_text().strip() and t.get_visible()]
    return min(sizes)


def fit(fig, handles, ncol=None, extras=None, pad=0.02, iters=10):
    """legend above the panels; margins are adjusted until the content fills the page exactly"""
    width, height = fig.get_size_inches()
    for _ in range(iters):
        for leg in list(fig.legends):
            leg.remove()
        for t in list(fig.texts):
            t.remove()
        fix_fonts(fig)
        if extras is not None:
            extras()
        figstyle.legend_top(fig, handles, ncol=ncol)
        fix_fonts(fig)
        fig.canvas.draw()
        tb = fig.get_tightbbox(fig.canvas.get_renderer())
        d = (pad - tb.x0, tb.x1 - (width - pad), tb.y1 - (height - pad), pad - tb.y0)
        if max(abs(x) for x in d) < 0.004:
            break
        sp = fig.subplotpars
        fig.subplots_adjust(left=sp.left + d[0] / width, right=sp.right - d[1] / width, top=sp.top - d[2] / height,
                            bottom=sp.bottom + d[3] / height)
    return d


FIGREPORT = []


def save_fixed(fig, name, width, height):
    """page exactly width x height, no cropping"""
    if name not in NAMEMAP:
        plt.close(fig)
        return
    name = NAMEMAP[name]
    OUT.mkdir(exist_ok=True)
    fix_fonts(fig)
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    out = (tb.x0 < -0.005 or tb.y0 < -0.005 or tb.x1 > width + 0.005 or tb.y1 > height + 0.005)
    fig.savefig(OUT / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None, "Title": None, "Author": None})
    FIGREPORT.append((name, width, height, min_fontsize(fig), out))
    print(f"staged {name} {width} x {height} in, min font {min_fontsize(fig):.1f} pt" + (" OVERFLOW" if out else ""), flush=True)
    plt.close(fig)


def legend(fig, handles, ncol=None):
    fix_fonts(fig)
    figstyle.legend_top(fig, handles, ncol=ncol)


def best_baseline(res, ok_only=True):
    """hit of the best baseline among those with a value (and recall within the tolerance when ok_only)"""
    vals = []
    for k in ("aker", "prox", "qvcache"):
        if k in res and (not ok_only or res[k][1] >= T - TOL - 1e-9):
            vals.append((res[k][0], k))
    return max(vals) if vals else None
