#!/usr/bin/env python3
"""Figures of the paper's evaluation (12-02), drawn for the page: full text width (7 in) or one column (3.35 in), 6.5 to 7.5 point
text, one shared legend above the panels, the systems' paper names (ReCal, Aker, Proximity+, QVCache, the backend alone). The data
come from the same result files and data functions as the internal plot scripts (plot_headline.py, plot_timing_v2.py,
plot_throughput_v2.py, pgvector/pg_compose.py, plot_backend_sweep.py, plot_drift_grid.py, plot_data_v7.py, plot_update_cost.py,
plot_scaling.py, plot_tsweep.py, plot_varyk.py), on the v9 runs.

  .venv-ann/bin/python simulations/approximate_hits/paper_figs.py [--out DIR] [--only hitrate latency ...]

Writes DIR/eval_<name>.pdf (for LaTeX) and DIR/eval_<name>.png (a preview to look at).
"""
import os
import sys
import json
import glob
import argparse
from pathlib import Path

# the internal scripts read these at import time: point them at the v9 runs
os.environ.setdefault("HEADLINE_OURS", "final_v9")
os.environ.setdefault("TIMING_OURS_ROOT", "final_v9")
os.environ.setdefault("TIMING_DEBT_SUB", "none")
os.environ.setdefault("DRIFT_ROOT", "drift_v9_timed")
os.environ.setdefault("DATA_V8_ROOT", "data_v9")
os.environ.setdefault("UPDATE_COST_VERSION", "v9")
os.environ.setdefault("SCALE_ROOT", "scale_v9")
os.environ.setdefault("SCALE_FINAL_ROOT", "final_v9")
os.environ.setdefault("TSWEEP_VERSION", "v9")
os.environ.setdefault("VARYK_OURS_ROOT", "varyk_v9")
os.environ.setdefault("VARYK_FINAL_ROOT", "final_v9")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "pgvector"))
sys.path.insert(0, str(HERE.parent.parent))

import numpy as np                                     # noqa: E402
import matplotlib                                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                        # noqa: E402
from matplotlib.lines import Line2D                    # noqa: E402
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator   # noqa: E402

RES = Path("simulations/approximate_hits/results")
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
PANELS = [("SPACEV, Zipf 0.6", "spacev-aker-0.6"), ("SPACEV, Zipf 0.99", "spacev-aker-0.99"), ("LAION-Prompts", "rc-diffusiondb"),
          ("TriviaQA, Zipf 0.6", "triviaqa-ip-0.6"), ("TriviaQA, Zipf 0.99", "triviaqa-ip-0.99"), ("MedRAG-Zipf", "medrag-ip-100k")]
SHORT = {"spacev-aker-0.6": "SPACEV 0.6", "spacev-aker-0.99": "SPACEV 0.99", "rc-diffusiondb": "LAION", "triviaqa-ip-0.6": "TriviaQA 0.6",
         "triviaqa-ip-0.99": "TriviaQA 0.99", "medrag-ip-100k": "MedRAG"}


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


# ---------------------------------------------------------------------------------------------------------------------------------
def fig_hitrate(out):
    """hit rate against cache size at T = 0.9 (exact backend); strip: recall of hits"""
    import plot_headline as H
    keys = [("ours_final", "recal", False), ("aker", "aker", False), ("proximity", "prox", False), ("qvcache", "qvcache", False),
            ("aker_paper", "aker", True), ("qvcache_paper", "qvcache", True)]
    fig = plt.figure(figsize=(FULL, 4.0))
    gs = fig.add_gridspec(5, 3, height_ratios=[3, 1.05, 0.62, 3, 1.05], hspace=0.12, wspace=0.2, left=0.06, right=0.995,
                          top=0.93, bottom=0.06)
    layout = [r for row in H.LAYOUT for r in row]
    for i, item in enumerate(layout):
        title, prep, stream, real = item[:4]
        budgets = item[4] if len(item) > 4 else H.BUDGETS
        data = {b: H.collect(prep, stream, b, real) for b in budgets}
        r0 = 0 if i < 3 else 3
        ax, st = fig.add_subplot(gs[r0, i % 3]), fig.add_subplot(gs[r0 + 1, i % 3])
        top = 1.0
        for k, sk, paper in keys:
            lab, col, mk, lw = SYS[sk]
            pts = [(j, data[b][k]) for j, b in enumerate(budgets) if data[b].get(k)]
            if not pts:
                continue
            ls = (0, (4, 2)) if paper else "-"
            ax.plot([p[0] for p in pts], [p[1]["hit"] for p in pts], color=col, ls=ls, lw=0.8 if paper else lw,
                    alpha=0.75 if paper else 1.0, zorder=3 if sk == "recal" else 2)
            st.plot([p[0] for p in pts], [p[1]["ret"] for p in pts], color=col, ls=ls, lw=0.6, alpha=0.6)
            for j, p in pts:
                filled = (p["ret"] >= T - 1e-9) if sk == "recal" else p["ok"]
                ax.plot(j, p["hit"], marker=mk, ms=3.6 if not paper else 3.0, mfc=col if filled else "white", mec=col, mew=0.9,
                        ls="none", zorder=4)
                st.plot(j, p["ret"], marker=mk, ms=2.8 if not paper else 2.4, mfc=col if filled else "white", mec=col, mew=0.8,
                        ls="none")
                top = max(top, p["hit"])
        ax.set_ylim(0, top * 1.12)
        cat_x(ax, [pct(b) for b in budgets])
        ax.tick_params(labelbottom=False)
        style_ax(ax, title.split(" (")[0].replace("MedRAG-Zipf 100K", "MedRAG-Zipf"))
        st.axhline(T, color="black", lw=0.6)
        st.set_ylim(0, 1.05)
        st.set_yticks([0, 0.5, 0.9])
        st.set_yticklabels(["0", ".5", ".9"])
        cat_x(st, [pct(b) for b in budgets])
        st.grid(alpha=0.3)
        if i % 3 == 0:
            ax.set_ylabel("hit rate (%)")
            st.set_ylabel("recall\nof hits")
        if i >= 3:
            st.set_xlabel("cache size (share of the database)")
    hs = [handle(k) for k in ("recal", "aker", "prox", "qvcache")] + [
        Line2D([], [], color=SYS["aker"][1], marker="D", ls=(0, (4, 2)), lw=0.8, ms=3.0, mfc="white", label="Aker, paper's settings"),
        Line2D([], [], color=SYS["qvcache"][1], marker="s", ls=(0, (4, 2)), lw=0.8, ms=3.0, mfc="white",
               label="QVCache, paper's settings"),
        Line2D([], [], **HOLLOW)]
    legend_top(fig, hs, ncol=4)
    save(fig, out, "hitrate")


# ---------------------------------------------------------------------------------------------------------------------------------
def qv_timed(w, b, root="qvcache_det", prefix="timed_"):
    """the QVCache timed run of the cell's chosen setting (final.json), or None"""
    d = RES / root / w / f"b{b:g}"
    try:
        tag = json.loads((d / "final.json").read_text())["setting"]
    except OSError:
        return None
    f = d / "runs" / f"{prefix}{tag}.json"
    return json.loads(f.read_text()) if f.exists() else None


def fig_latency(out):
    """speedup in mean single-client latency over DiskANN alone"""
    import plot_timing_v2 as TM
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.1))
    fig.subplots_adjust(left=0.07, right=0.995, top=0.9, bottom=0.08, wspace=0.22, hspace=0.42)
    for i, (title, w) in enumerate(PANELS):
        ax = axes.ravel()[i]
        bs = sorted({float(Path(f).parts[-3][1:]) for f in glob.glob(str(RES / "final_v9" / w / "b*" / "timed" / "ogreedy.json"))})
        rows = {b: TM.cell(w, b) for b in bs}
        rows = {b: r for b, r in rows.items() if r}
        for b, r in rows.items():                     # QVCache: the timed run of its chosen setting
            q = qv_timed(w, b)
            if q is not None:
                r["qvcache"] = TM.stats(q, r["backend"])
        bs = sorted(rows)
        vals = []
        ax.axhline(1.0, color="0.45", ls="--", lw=0.8)
        for key, sk in (("ours", "recal"), ("aker", "aker"), ("prox", "prox"), ("qvcache", "qvcache")):
            lab, col, mk, lw = SYS[sk]
            pts = [(j, rows[b]["backend"] / rows[b][key]["mean"]) for j, b in enumerate(bs) if key in rows[b]]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, lw=lw, zorder=3 if sk == "recal" else 2)
                vals += [p[1] for p in pts]
        free = [(j, 1.0 / (1.0 - rows[b]["ours"]["hit"])) for j, b in enumerate(bs)]
        ax.plot([p[0] for p in free], [p[1] for p in free], color=SYS["recal"][1], ls=":", lw=1.0)
        vals += [p[1] for p in free]
        log_ticks(ax, min(vals + [1.0]) * 0.9, max(vals) * 1.15)
        cat_x(ax, [pct(b) for b in bs])
        style_ax(ax, title)
        if i % 3 == 0:
            ax.set_ylabel("speedup")
        if i >= 3:
            ax.set_xlabel(XCACHE)
    hs = [Line2D([], [], color="0.45", ls="--", lw=0.8, label="DiskANN alone")] + [handle(k) for k in ("recal", "aker", "prox", "qvcache")] + [
        Line2D([], [], color=SYS["recal"][1], ls=":", lw=1.0, label="ReCal if deciding and serving cost nothing")]
    legend_top(fig, hs)
    save(fig, out, "latency")


# ---------------------------------------------------------------------------------------------------------------------------------
def replays(tag, ours_arm="ours"):
    data = {}
    for f in glob.glob(str(RES / "throughput" / f"replay_{tag}_*_b*.json")):
        name = Path(f).stem[len(f"replay_{tag}_"):]
        w, b = name.rsplit("_b", 1)
        try:
            float(b)
        except ValueError:
            continue
        arms = {x["arm"]: x for x in json.loads(Path(f).read_text())}
        if ours_arm != "ours" and ours_arm in arms:
            arms["ours"] = arms[ours_arm]
        data.setdefault(w, {})[float(b)] = arms
    return data


def fig_throughput(out):
    """closed-loop throughput relative to DiskANN alone (16 clients, 8 DiskANN processes, 8 cache workers)"""
    data = replays("v8w8", "ours_auto")
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.1))
    fig.subplots_adjust(left=0.07, right=0.995, top=0.9, bottom=0.08, wspace=0.22, hspace=0.42)
    for i, (title, w) in enumerate(PANELS):
        ax = axes.ravel()[i]
        d = data.get(w, {})
        bs = sorted(d)
        ax.axhline(1.0, color="0.45", ls="--", lw=0.8)
        vals = [1.0]
        for key, sk in (("ours", "recal"), ("aker", "aker"), ("proximity", "prox"), ("qvcache_official", "qvcache")):
            lab, col, mk, lw = SYS[sk]
            pts = [(j, d[b][key]["qps"] / d[b]["none"]["qps"]) for j, b in enumerate(bs) if key in d[b] and "none" in d[b]]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, lw=lw, zorder=3 if sk == "recal" else 2)
                vals += [p[1] for p in pts]
        ax.set_ylim(min(vals) * 0.9, max(vals) * 1.1)
        cat_x(ax, [pct(b) for b in bs])
        style_ax(ax, title)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
        if i % 3 == 0:
            ax.set_ylabel("throughput speedup")
        if i >= 3:
            ax.set_xlabel(XCACHE)
    hs = [Line2D([], [], color="0.45", ls="--", lw=0.8, label="DiskANN alone")] + [handle(k) for k in ("recal", "aker", "prox", "qvcache")]
    legend_top(fig, hs)
    save(fig, out, "throughput")


# ---------------------------------------------------------------------------------------------------------------------------------
def fig_pgvector(out):
    """composed speedup over pgvector alone, 16 GB container (top) and data in memory (bottom)"""
    import pg_compose as C
    deps = [(d, root) for d, root, _ in C.DEPS if d in ("aker", "host")]
    order = [w for _, w in PANELS]
    fig, axes = plt.subplots(2, 6, figsize=(FULL, 3.0))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.87, bottom=0.12, wspace=0.42, hspace=0.62)
    cache = {}
    for r, (dep, root) in enumerate(deps):
        for c, w in enumerate(order):
            ax = axes[r, c]
            f = RES / root / w / "backend_s50.json"
            if not f.exists():
                ax.set_visible(False)
                continue
            L = json.loads(f.read_text())["limit10"]["mean_ms"]
            bs = C.BUDGETS.get(w, C.DEFAULT_B)
            vals = [1.0]
            ax.axhline(1.0, color="0.45", ls="--", lw=0.8)
            for tech, sk in (("ours", "recal"), ("Aker", "aker"), ("Proximity+", "prox"), ("QVCache", "qvcache")):
                lab, col, mk, lw = SYS[sk]
                pts = []
                for j, b in enumerate(bs):
                    if (w, b) not in cache:
                        cache[(w, b)] = C.runs(w, b, "pg_v9")
                    R = cache[(w, b)]
                    if tech in R:
                        hit, dt, rec = R[tech]
                        pts.append((j, L / float(np.mean(dt + np.where(hit, 0.0, L))), rec))
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=lw * 0.9, zorder=3 if sk == "recal" else 2)
                    for j, sp, rec in pts:
                        ax.plot(j, sp, marker=mk, ms=2.8, color=col, mfc=col if rec >= T - TOL else "white", mew=0.8, ls="none")
                    vals += [p[1] for p in pts]
            ax.set_ylim(min(vals) * 0.92, max(vals) * 1.12)
            ax.set_xticks(range(len(bs)))
            ax.set_xticklabels([pct(b).replace("0.", ".") for b in bs], fontsize=5.6)
            ax.set_xlim(-0.35, len(bs) - 0.65)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
            ax.tick_params(axis="y", labelsize=5.8)
            ax.grid(alpha=0.3)
            lat = f"{L / 1000:.1f} s" if L >= 1000 else f"{L:.0f} ms" if L >= 10 else f"{L:.1f} ms"
            ax.set_title(SHORT[w], fontsize=6.6, loc="left", fontweight="bold", pad=8.5)
            ax.annotate(f"pgvector: {lat}", xy=(0, 1), xycoords="axes fraction", xytext=(0, 1.8), textcoords="offset points",
                        ha="left", va="bottom", fontsize=6.0, color="0.2")
            if c == 0:
                ax.set_ylabel({"aker": "16 GB container\nspeedup", "host": "data in memory\nspeedup"}[dep])
    fig_xlabel(fig, XCACHE, axes[1])
    hs = [Line2D([], [], color="0.45", ls="--", lw=0.8, label="pgvector alone")] + [handle(k) for k in ("recal", "aker", "prox", "qvcache")] + [
        Line2D([], [], **HOLLOW)]
    legend_top(fig, hs, ncol=6)
    save(fig, out, "pgvector")


# ---------------------------------------------------------------------------------------------------------------------------------
def lance_run(f):
    """(hit, dt_ms, recall of hits) of a timed run in front of LanceDB, or None while it is missing / running"""
    f = Path(f)
    if not f.exists() or not (f.name.startswith("timedf_") or (f.parent / "DONE").exists()):
        return None
    r = json.loads(f.read_text())
    t = r["timing"]
    if r.get("log"):
        L = r["log"]
        s = sum(b["served"] for b in L)
        rec = sum(b["served_retention_sum"] for b in L) / max(s, 1)
    else:                                       # QVCache: the run's own recall of hits
        rec = float(np.mean(r["retention"]))
    return np.asarray(t["hit"], bool), np.asarray(t["dt_ms"], float), rec


def fig_lance(out):
    """composed speedup in mean single-client latency over LanceDB alone (tables on S3); ReCal's misses are charged LanceDB's latency
    for ReCal's deeper miss query (its answer list of depth R), the other caches' misses LanceDB's latency for the top 10"""
    import pg_compose as C
    order = [w for _, w in PANELS]
    fig, axes = plt.subplots(1, 6, figsize=(FULL, 1.55))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.78, bottom=0.2, wspace=0.42)
    for c, w in enumerate(order):
        ax = axes[c]
        info = json.loads((RES / "backends" / f"{w}-lance" / "lance.json").read_text())
        lt = RES / "timing_v6" / f"{w}-lance"
        l10 = float(np.mean(np.load(lt / "backend_s50_lat.npy"))) * 1e3
        lR = float(np.mean(np.load(lt / f"backend_s50_lat_k{info['deep']}.npy"))) * 1e3
        bs = C.BUDGETS.get(w, C.DEFAULT_B)
        vals = [1.0]
        ax.axhline(1.0, color="0.45", ls="--", lw=0.8)
        for tech, sk in (("ours", "recal"), ("aker", "aker"), ("prox", "prox"), ("qvcache", "qvcache")):
            lab, col, mk, lw = SYS[sk]
            pts = []
            for j, b in enumerate(bs):
                d = f"b{b}"
                if tech == "ours":
                    f = RES / "lance_v9" / w / d / "timed" / "ogreedy.json"
                elif tech in ("aker", "prox"):
                    f = RES / "lance_aker" / w / d / f"{tech}_timed" / "aker.json"
                else:
                    try:
                        tag = json.loads((RES / "qvcache_det_lance" / w / d / "final.json").read_text())["setting"]
                    except OSError:
                        continue
                    f = RES / "qvcache_det_lance" / w / d / "runs" / f"timedf_{tag}.json"
                r = lance_run(f)
                if r is None:
                    continue
                hit, dt, rec = r
                miss = lR if tech == "ours" else l10
                pts.append((j, l10 / float(np.mean(dt + np.where(hit, 0.0, miss))), rec))
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=lw * 0.9, zorder=3 if sk == "recal" else 2)
                for j, sp, rec in pts:
                    ax.plot(j, sp, marker=mk, ms=2.8, color=col, mfc=col if rec >= (T if sk == "recal" else T - TOL) else "white",
                            mew=0.8, ls="none")
                vals += [p[1] for p in pts]
        ax.set_ylim(min(vals) * 0.9, max(vals) * 1.12)
        ax.set_xticks(range(len(bs)))
        ax.set_xticklabels([pct(b).replace("0.", ".") for b in bs], fontsize=5.6)
        ax.set_xlim(-0.35, len(bs) - 0.65)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
        ax.tick_params(axis="y", labelsize=5.8)
        ax.grid(alpha=0.3)
        ax.set_title(SHORT[w], fontsize=6.6, loc="left", fontweight="bold", pad=8.5)
        ax.annotate(f"{l10:.0f} / {lR:.0f} ms", xy=(0, 1), xycoords="axes fraction", xytext=(0, 1.8), textcoords="offset points",
                    ha="left", va="bottom", fontsize=6.0, color="0.2")
        if c == 0:
            ax.set_ylabel("speedup")
    fig_xlabel(fig, XCACHE, axes)
    hs = [Line2D([], [], color="0.45", ls="--", lw=0.8, label="LanceDB alone")] + [handle(k) for k in ("recal", "aker", "prox", "qvcache")] + [
        Line2D([], [], **HOLLOW)]
    legend_top(fig, hs, ncol=6)
    save(fig, out, "lance")


# ---------------------------------------------------------------------------------------------------------------------------------
def fig_backend_latency(out):
    """speedup in mean latency against the backend's latency per query (cache 1%; MedRAG-Zipf 0.1%)"""
    import plot_backend_sweep as BS
    marks = {"DiskANN (SSD)": ("o", "DiskANN"), "pgvector, 16 GB container": ("v", "pgvector, 16 GB container"),
             "pgvector, in memory": ("^", "pgvector, in memory"), "LanceDB on S3": ("*", "LanceDB on S3")}
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.2), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.88, bottom=0.11, wspace=0.2, hspace=0.32)
    L = BS.L
    for i, (title, w) in enumerate(PANELS):
        ax = axes.ravel()[i]
        b = "0.001" if w == "medrag-ip-100k" else "0.01"
        runs = {"recal": BS.run(RES / "final_v9" / w / f"b{b}" / "timed" / "ogreedy.json"),
                "aker": BS.run(RES / "final_aker" / w / f"b{b}" / "aker_timed" / "aker.json"),
                "prox": BS.run(RES / "final_aker" / w / f"b{b}" / "prox_timed" / "aker.json"), "qvcache": BS.qv(w, b)}
        be = BS.backends(w)
        vals = []
        for sk, r in runs.items():
            if r is None:
                continue
            dt, hit = r
            sp = L / (dt.mean() + (1 - hit.mean()) * L)
            lab, col, mk, lw = SYS[sk]
            ax.plot(L, sp, color=col, lw=lw, zorder=3 if sk == "recal" else 2)
            vals += list(sp)
            if sk == "recal":
                for bn, lv in be.items():
                    m = marks.get(bn)
                    if m:
                        ax.plot([lv], [lv / (dt.mean() + (1 - hit.mean()) * lv)], m[0], color="0.15", mfc="white", mew=0.8,
                                ms=4.2 if m[0] != "*" else 6.0, zorder=5)
        ax.axhline(1.0, color="0.45", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000]))
        ax.xaxis.set_major_formatter(FixedFormatter(["1 ms", "10 ms", "100 ms", "1 s", "10 s"]))
        ax.xaxis.set_minor_locator(NullLocator())
        log_ticks(ax, max(0.2, min(vals) * 0.9), max(vals) * 1.2)
        style_ax(ax, f"{title}, cache {pct(b)}")
        if i % 3 == 0:
            ax.set_ylabel("speedup")
        if i >= 3:
            ax.set_xlabel("backend latency per query")
    hs = [handle(k, marker=False) for k in ("recal", "aker", "prox", "qvcache")] + [
        Line2D([], [], marker=m, ls="none", color="0.15", mfc="white", mew=0.8, ms=4.2 if m != "*" else 6.0, label=lab)
        for m, lab in marks.values()]
    legend_top(fig, hs, ncol=4)
    save(fig, out, "backend_latency")


# ---------------------------------------------------------------------------------------------------------------------------------
def fig_drift(out):
    """per batch of 1000 queries: hit rate, throughput, recall of hits, around workload shifts"""
    import plot_drift_grid as DG
    rows = ["hit rate (%)", "throughput (queries/s)", "recall of hits"]
    fig, axes = plt.subplots(3, 4, figsize=(FULL, 3.9), sharex="col")
    fig.subplots_adjust(left=0.075, right=0.995, top=0.9, bottom=0.08, wspace=0.24, hspace=0.14)
    titles = {"spacev-aker-0.6": "SPACEV, Zipf 0.6", "triviaqa-ip-0.6": "TriviaQA, Zipf 0.6", "rc-diffusiondb": "LAION-Prompts",
              "medrag-ip-100k": "MedRAG-Zipf"}
    for c, (w, st, _) in enumerate(DG.CELLS):
        z = np.load(RES / "online" / w / "streams.npz")
        ph = z["phase_multishift"] if st == "multishift" else (z["phase_shift"] if "phase_shift" in z.files else z["phase"])
        starts = [int(np.flatnonzero(ph == p)[0]) for p in range(int(ph.max()) + 1)] + [len(ph)]
        rp = DG.TIMED / w / st / "replay.json"
        replay = {x["arm"]: x for x in json.loads(rp.read_text())} if rp.exists() else {}
        r = DG.load_json(DG.TIMED / w / st / "ours_s0" / "ogreedy.json")
        back = DG.backend_ms(r["args"]) if r else np.nan
        series = []
        if r:
            series.append(("recal", DG.per_batch(r), replay.get("ours")))
        for mode, sk in (("aker", "aker"), ("prox", "prox"), ("qvcache", "qvcache")):
            s = DG.baseline(w, st, mode, back)
            if s is not None:
                series.append((sk, s, replay.get(mode)))
        for sk, (t, hit, lat, ret), rx in series:
            lab, col, mk, lw = SYS[sk]
            lw = lw * 0.8
            axes[0, c].plot(t / 1000, 100 * hit, color=col, lw=lw, zorder=3 if sk == "recal" else 2)
            axes[2, c].plot(t / 1000, ret, color=col, lw=lw * 0.9, zorder=3 if sk == "recal" else 2)
            if rx and "batch_qps" in rx:
                q = np.asarray(rx["batch_qps"])
                axes[1, c].plot(t[:len(q)] / 1000, q, color=col, lw=lw, zorder=3 if sk == "recal" else 2)
        x = replay.get("none")
        if x and "batch_qps" in x:
            tt = (np.arange(len(x["batch_qps"])) * 1000 + starts[0] + 21000) / 1000
            axes[1, c].plot(tt, x["batch_qps"], color="0.45", ls="--", lw=0.8)
        if not axes[1, c].lines:
            axes[1, c].text(0.5, 0.5, "replay pending", transform=axes[1, c].transAxes, ha="center", va="center", color="0.4")
        else:                                   # log scale: ReCal's throughput on MedRAG-Zipf is 40 times DiskANN's
            q = np.concatenate([ln.get_ydata() for ln in axes[1, c].lines])
            q = q[np.isfinite(q) & (q > 0)]
            log_ticks(axes[1, c], q.min() * 0.85, q.max() * 1.2, suffix="")
        for p in range(len(starts) - 1):        # the same policy on a stationary stream of each phase's mix
            key = "A" if (st == "multishift" and p in (0, 3)) or (st == "shift" and p == 0) else (
                "B" if (st == "multishift" and p == 2) or (st == "shift" and p == 1) else None)
            o = DG.oracle(w, key) if key else None
            if o is not None:
                to, ho = o
                xx = starts[p] + to
                m = xx <= starts[p + 1]
                axes[0, c].plot(xx[m] / 1000, 100 * ho[m], color="black", lw=0.7, ls="-", alpha=0.8, zorder=1)
        for k in range(3):
            for s0 in starts[1:-1]:
                axes[k, c].axvline(s0 / 1000, color="0.2", ls=":", lw=0.7)
            axes[k, c].grid(alpha=0.3)
        axes[2, c].axhline(T, color="red", lw=0.6, ls="--")
        axes[2, c].set_ylim(0.6, 1.01)
        axes[0, c].set_ylim(bottom=0)
        axes[0, c].set_title(titles[w], loc="left", fontweight="bold")
        axes[2, c].set_xlabel("query (thousands)")
        if c == 0:
            for k in range(3):
                axes[k, c].set_ylabel(rows[k])
    hs = [handle(k, marker=False) for k in ("recal", "aker", "prox", "qvcache")] + [
        Line2D([], [], color="black", lw=0.7, label="ReCal on a fresh cache of each phase"),
        Line2D([], [], color="0.45", ls="--", lw=0.8, label="DiskANN alone"),
        Line2D([], [], color="0.2", ls=":", lw=0.7, label="workload shift")]
    legend_top(fig, hs, ncol=4)
    save(fig, out, "drift")


# ---------------------------------------------------------------------------------------------------------------------------------
def fig_updates(out):
    """informed data changes: per batch hit rate, recall of hits and damage, burst and gradual"""
    import plot_data_v7 as DV
    lines = [(DV.V8_ROOT, "debt_s0", "ReCal", SYS["recal"][1], "-", 1.3),
             ("data_v7_noaudcand", "none_s0", "ReCal without the damage budget", "#7f7f7f", "-", 0.8),
             ("data_v7_noaudcand", "frozen_s0", "ReCal with the threshold frozen", "#b0b0b0", ":", 0.9),
             ("base", "aker", "Aker", SYS["aker"][1], "-", 0.9), ("base", "aker_d10", "Aker with its update reserve", SYS["aker"][1], "--", 0.8),
             ("base", "prox", "Proximity+", SYS["prox"][1], "-", 0.9)]
    rows = ["hit rate (%)", "recall of hits", "damage"]
    fig, axes = plt.subplots(3, 4, figsize=(FULL, 3.7), sharex="col")
    fig.subplots_adjust(left=0.075, right=0.995, top=0.87, bottom=0.08, wspace=0.26, hspace=0.14)
    titles = ["SPACEV, burst", "TriviaQA, burst", "SPACEV, gradual", "TriviaQA, gradual"]
    for c, (title, w, sched) in enumerate(DV.COLS):
        first = None
        steps = None
        for src, stem, lab, col, ls, lw in lines:
            if src != "base":
                f = RES / src / w / f"shell_{sched}" / stem / "ogreedy.json"
                if not (f.parent / "DONE").exists():
                    continue
            else:
                f = RES / "data_base" / w / f"shell_{sched}" / f"{stem}.json"
                if not f.exists():
                    continue
            r = json.loads(f.read_text())
            t, hit, ret, dmg, ev = DV.series(r["log"])
            first = first or ev
            if src == DV.V8_ROOT:
                steps = DV.budget_steps(r, t[-1])
            axes[0, c].plot(t / 1000, hit, color=col, ls=ls, lw=lw)
            axes[1, c].plot(t / 1000, ret, color=col, ls=ls, lw=lw * 0.9)
            axes[2, c].plot(t / 1000, dmg, color=col, ls=ls, lw=lw)
        for k in range(3):
            if sched == "burst" and first:
                axes[k, c].axvline(first / 1000, color="0.2", ls=":", lw=0.7)
            axes[k, c].grid(alpha=0.3)
        if steps is not None:
            axes[2, c].step(steps[0] / 1000, steps[1], where="post", color="red", ls="--", lw=0.7)
        axes[1, c].axhline(T, color="red", lw=0.6, ls="--")
        axes[1, c].set_ylim(0.7, 1.0)
        axes[0, c].set_ylim(bottom=0)
        axes[2, c].set_yscale("symlog", linthresh=10)
        top = 1.5 * max(max(np.nanmax(ln.get_ydata()) for ln in axes[2, c].lines if len(ln.get_ydata())), 10)
        axes[2, c].set_ylim(0, top)
        tk = [t for t in (0, 10, 30, 100, 300, 1000) if t <= top]
        axes[2, c].yaxis.set_major_locator(FixedLocator(tk))
        axes[2, c].yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in tk]))
        axes[2, c].yaxis.set_minor_locator(NullLocator())
        axes[0, c].set_title(titles[c], loc="left", fontweight="bold")
        axes[2, c].set_xlabel("query (thousands)")
        if c == 0:
            for k in range(3):
                axes[k, c].set_ylabel(rows[k])
    hs = [Line2D([], [], color=col, ls=ls, lw=lw, label=lab) for _, _, lab, col, ls, lw in lines]
    hs = hs[:3] + [Line2D([], [], color="red", ls="--", lw=0.7, label="ReCal's damage budget")] + hs[3:] + [
        Line2D([], [], color="0.2", ls=":", lw=0.7, label="burst of updates")]
    legend_top(fig, hs, ncol=4)
    save(fig, out, "updates")


# ---------------------------------------------------------------------------------------------------------------------------------
def fig_update_cost(out):
    """CPU time per database update: ReCal's entries, Aker, Proximity+, and DiskANN's own index update (one column)"""
    import plot_update_cost as UC
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.55), sharey=True)
    fig.subplots_adjust(left=0.15, right=0.995, top=0.8, bottom=0.17, wspace=0.08)
    arms = [("DiskANN index", "0.35"), ("ReCal", SYS["recal"][1]), ("Aker", SYS["aker"][1]), ("Proximity+", SYS["prox"][1])]
    for c, (w, title) in enumerate(UC.WORKLOADS):
        o, d = UC.ours(w, "burst"), UC.diskann(w)
        a, p = UC.base(w, "burst", "aker"), UC.base(w, "burst", "prox")
        vals = {"DiskANN index": (d["insert"], d["delete"]), "ReCal": (o["insert"], o["delete"]),
                "Aker": (a["insert"], a["delete"]), "Proximity+": (p["insert"], p["delete"])}
        ax = axes[c]
        wd = 0.2
        for j, (name, col) in enumerate(arms):
            ax.bar(np.arange(2) + (j - 1.5) * wd, vals[name], width=wd, color=col)
        ax.axhline(1e3 * UC.search_ms(w), color="black", ls="--", lw=0.7)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["insert", "delete"])
        ax.set_title(title.replace(" (Zipf 0.6)", ""), loc="left", fontweight="bold")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("CPU time per\nupdate (µs)")
    hs = [matplotlib.patches.Patch(color=col, label=name) for name, col in arms] + [
        Line2D([], [], color="black", ls="--", lw=0.7, label="one DiskANN search")]
    legend_top(fig, hs, ncol=3)
    save(fig, out, "update_cost")


# ---------------------------------------------------------------------------------------------------------------------------------
def fig_scaling(out):
    """hit rate at T = 0.9 against the number of vectors (SPACEV prefixes), cache a fixed share of the database"""
    import plot_scaling as SC
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.75))
    fig.subplots_adjust(left=0.065, right=0.995, top=0.8, bottom=0.2, wspace=0.24)
    for c, (title, w, b) in enumerate(SC.PANELS):
        ax = axes[c]
        top = 1.0
        for tech, sk in (("ours", "recal"), ("aker", "aker"), ("prox", "prox"), ("qvcache", "qvcache")):
            lab, col, mk, lw = SYS[sk]
            pts = [(j, SC.point(tech, w, b, n)) for j, n in enumerate(SC.NS)]
            pts = [(j, p) for j, p in pts if p]
            if not pts:
                continue
            ax.plot([j for j, _ in pts], [p[0] for _, p in pts], color=col, lw=lw, zorder=3 if sk == "recal" else 2)
            for j, p in pts:
                ok = p[1] >= (T if sk == "recal" else T - TOL)
                ax.plot(j, p[0], marker=mk, ms=3.4, color=col, mfc=col if ok else "white", mew=0.9, ls="none")
                top = max(top, p[0])
        ax.set_ylim(0, top * 1.12)
        cat_x(ax, [f"{n // 1_000_000}M" for n in SC.NS])
        style_ax(ax, title.replace("SPACEV Zipf", "Zipf"))
        ax.set_xlabel("vectors in the database")
        if c == 0:
            ax.set_ylabel("hit rate (%)")
    legend_top(fig, [handle(k) for k in ("recal", "aker", "prox", "qvcache")] + [Line2D([], [], **HOLLOW)])
    save(fig, out, "scaling")


# ---------------------------------------------------------------------------------------------------------------------------------
def fig_tsweep(out):
    """hit rate (top) and recall of hits (bottom) against the target T, baselines tuned to each target"""
    import plot_tsweep as TS
    fig, axes = plt.subplots(2, 6, figsize=(FULL, 2.6), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.07, right=0.995, top=0.84, bottom=0.12, wspace=0.42, hspace=0.12)
    lows = []
    for c, (title, w, b) in enumerate(TS.CELLS):
        ax, st = axes[0, c], axes[1, c]
        top = 1.0
        for tech, sk in (("ours", "recal"), ("aker", "aker"), ("prox", "prox"), ("qvcache", "qvcache")):
            lab, col, mk, lw = SYS[sk]
            pts = [(Tt, TS.point(tech, w, b, Tt)) for Tt in TS.TS]
            pts = [(Tt, p) for Tt, p in pts if p]
            if not pts:
                continue
            ax.plot([Tt for Tt, _ in pts], [p[0] for _, p in pts], color=col, lw=lw * 0.9, zorder=3 if sk == "recal" else 2)
            st.plot([Tt for Tt, _ in pts], [p[1] for _, p in pts], color=col, lw=0.6, alpha=0.7)
            for Tt, p in pts:
                ok = p[1] >= (Tt if sk == "recal" else Tt - TOL)
                ax.plot(Tt, p[0], marker=mk, ms=2.9, color=col, mfc=col if ok else "white", mew=0.8, ls="none")
                st.plot(Tt, p[1], marker=mk, ms=2.4, color=col, mfc=col if ok else "white", mew=0.7, ls="none")
                top = max(top, p[0])
                lows.append(p[1])
        st.plot([0.78, 0.97], [0.78, 0.97], color="black", lw=0.6)
        ax.set_ylim(0, top * 1.12)
        st.set_xlim(0.78, 0.97)
        st.set_xticks(TS.TS)
        st.set_xticklabels([f"{Tt:g}".lstrip("0") for Tt in TS.TS])
        ax.grid(alpha=0.3)
        st.grid(alpha=0.3)
        name = SHORT[w] + ", " + pct(b)
        ax.set_title(name, loc="left", fontweight="bold", fontsize=6.6)
        st.set_xlabel("target $T$")
        if c == 0:
            ax.set_ylabel("hit rate (%)")
            st.set_ylabel("recall of hits")
    lo = min(0.75, np.floor((min(lows) - 0.015) * 20) / 20)
    for st in axes[1]:
        st.set_ylim(lo, 1.0)
        tk = [t for t in (0.6, 0.7, 0.8, 0.9, 1.0) if t >= lo]
        st.set_yticks(tk)
        st.set_yticklabels([f"{t:g}".lstrip("0") if t < 1 else "1" for t in tk])
    hs = [handle(k) for k in ("recal", "aker", "prox", "qvcache")] + [Line2D([], [], color="black", lw=0.6, label="recall = $T$"),
                                                                       Line2D([], [], **HOLLOW)]
    legend_top(fig, hs, ncol=6)
    save(fig, out, "tsweep")


# ---------------------------------------------------------------------------------------------------------------------------------
def fig_varyk(out):
    """hit rate (top) and recall of hits (bottom) at T = 0.9 against K"""
    import plot_varyk as VK
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 2.3), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.07, right=0.995, top=0.83, bottom=0.13, wspace=0.2, hspace=0.12)
    for c, (title, w, b) in enumerate(VK.CELLS):
        ax, st = axes[0, c], axes[1, c]
        top = 1.0
        for tech, sk in (("ours", "recal"), ("aker", "aker"), ("prox", "prox"), ("qvcache", "qvcache")):
            lab, col, mk, lw = SYS[sk]
            pts = [(j, VK.point(tech, w, b, k)) for j, k in enumerate(VK.KS)]
            pts = [(j, p) for j, p in pts if p]
            if not pts:
                continue
            ax.plot([j for j, _ in pts], [p[0] for _, p in pts], color=col, lw=lw, zorder=3 if sk == "recal" else 2)
            st.plot([j for j, _ in pts], [p[1] for _, p in pts], color=col, lw=0.6, alpha=0.7)
            for j, p in pts:
                ok = p[1] >= (T if sk == "recal" else T - TOL)
                ax.plot(j, p[0], marker=mk, ms=3.4, color=col, mfc=col if ok else "white", mew=0.9, ls="none")
                st.plot(j, p[1], marker=mk, ms=2.6, color=col, mfc=col if ok else "white", mew=0.8, ls="none")
                top = max(top, p[0])
        st.axhline(T, color="black", lw=0.6)
        ax.set_ylim(0, top * 1.12)
        st.set_ylim(0.75, 1.0)
        st.set_yticks([0.8, 0.9, 1.0])
        st.set_yticklabels([".8", ".9", "1"])
        cat_x(st, [str(k) for k in VK.KS])
        ax.grid(alpha=0.3)
        st.grid(alpha=0.3)
        ax.set_title(title.replace("MedRAG-Zipf 100K", "MedRAG-Zipf"), loc="left", fontweight="bold")
        st.set_xlabel("$K$")
        if c == 0:
            ax.set_ylabel("hit rate (%)")
            st.set_ylabel("recall of hits")
    legend_top(fig, [handle(k) for k in ("recal", "aker", "prox", "qvcache")] + [Line2D([], [], **HOLLOW)])
    save(fig, out, "varyk")


FIGS = {"hitrate": fig_hitrate, "latency": fig_latency, "throughput": fig_throughput, "pgvector": fig_pgvector, "lance": fig_lance,
        "backend_latency": fig_backend_latency, "drift": fig_drift, "updates": fig_updates, "update_cost": fig_update_cost,
        "scaling": fig_scaling, "tsweep": fig_tsweep, "varyk": fig_varyk}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "latest" / "paper"))
    ap.add_argument("--only", nargs="+", default=list(FIGS))
    a = ap.parse_args()
    for name in a.only:
        FIGS[name](Path(a.out))


if __name__ == "__main__":
    main()
