#!/usr/bin/env python3
"""Figures and tables of the final evaluation, drawn from tidy records.

Every function takes records (lists of dicts) and an output directory; the CLI reads them from JSON files or, for run-based
figures, from a runs directory of <cell>_<arm>[_timed]_s<seed>/ogreedy.json (see final_data.py).

  python simulations/approximate_hits/final_figs.py FIGURE --runs DIR | --table FILE [--out DIR]

Table keys (JSON lists of dicts):
  perf     cell, budget, arm (none|node|ours|aker|prox|qvcache|phi), lat_ms, qps; phi for arm=phi; hit for arm=ours
  baseline cell, budget, system (aker|prox|qvcache), hit, recall, ok, paper (optional)
  lance    cell, budget, hit, cache_ms, normal_ms, deep_ms
  series   cell, arm, t, hit, recall
  scaling  system, budget, size, hit
  tk       kind (t|k), value, cell, system, hit, recall
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

import numpy as np                                     # noqa: E402
import matplotlib                                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                        # noqa: E402
from matplotlib.lines import Line2D                    # noqa: E402

import final_data as D                                 # noqa: E402
import miss_fetch                                      # noqa: E402
import paper_figs as P                                 # noqa: E402

T = D.T
FULL = P.FULL
SYS = dict(P.SYS, node=("Node cache, equal memory", "#CC79A7", "^", 1.4))
PANELS = P.PANELS
SHORT = P.SHORT
XCACHE = P.XCACHE
ARMS = (("ours", "recal"), ("node", "node"), ("aker", "aker"), ("prox", "prox"), ("qvcache", "qvcache"))
CELL_ORDER = [c for _, c in PANELS]


def handle(key, **kw):
    lab, col, mk, lw = SYS[key]
    return Line2D([], [], color=col, marker=mk, lw=lw, ms=3.6, label=lab, **kw)


def grid(nrows, ncols, height, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=(FULL, height), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.9, bottom=0.09, wspace=0.22, hspace=0.45, **kw)
    return fig, axes


def cell_axes(axes, cells):
    """Map cell -> axis in the order of PANELS; unused axes are hidden."""
    flat = list(axes.ravel())
    for ax in flat[len(cells):]:
        ax.set_visible(False)
    return dict(zip(cells, flat))


def present(cells, ordering=CELL_ORDER):
    return [c for c in ordering if c in set(cells)]


def title_of(cell):
    return dict((c, t) for t, c in PANELS).get(cell, cell)


def by_cell_budget(recs):
    out = defaultdict(lambda: defaultdict(dict))
    for r in recs:
        out[r["cell"]][r["budget"]][r["arm"]] = r
    return out


# ---- tables ----------------------------------------------------------------------------------------------------------------
def write_table(rows, headers, out, name, caption=""):
    """rows: list of lists of strings. Writes NAME.csv, NAME.md and NAME.tex under out."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    md = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] + ["| " + " | ".join(r) + " |" for r in rows]
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    tex = [r"\begin{tabular}{" + "l" * 2 + "r" * (len(headers) - 2) + "}", r"\toprule", " & ".join(headers) + r" \\", r"\midrule"]
    tex += [" & ".join(c.replace("_", r"\_").replace("%", r"\%") for c in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / f"{name}.tex").write_text("\n".join(tex) + "\n")
    print(f"wrote {out / name}.[csv|md|tex]", flush=True)
    return rows


def pct1(x):
    return f"{100 * x:.1f}%"


def table_guarantee(recs, out, arm=None):
    """Hit rate, recall of hits and windows below T per cell and budget (mean over seeds, untimed runs)."""
    rows = []
    for r in D.seed_mean([r for r in recs if not r["timed"] and (arm is None or r["arm"] == arm)]):
        rows.append([title_of(r["cell"]), f"{100 * r['budget']:g}%", r["arm"], ",".join(map(str, r["seeds"])), pct1(r["hit"]),
                     f"{r['recall']:.4f}", f"{r['min_recall']:.4f}", f"{r['below']}/{r['windows']}",
                     f"{r['recall_exact']:.4f}", f"{r['below_exact']}/{r['windows']}"])
    return write_table(rows, ["cell", "cache", "arm", "seeds", "hit rate", "recall of hits (labels)", "min recall (labels)",
                              "windows below T (labels)", "recall of hits (exact ranking)", "windows below T (exact ranking)"], out,
                       "table_guarantee")


def code_label(r):
    return "PQ" if r["shell_code"] == "pq" else f"{r['bits']}-bit"


def table_shell_codes(recs, out):
    """Shell-sample code (own n-bit codes or the backend's PQ codes): hit rate, recall, sampling rate, sample memory."""
    groups = defaultdict(list)
    for r in recs:
        if not r["timed"]:
            groups[(r["cell"], code_label(r))].append(r)
    rows = []
    for (cell, code), g in sorted(groups.items()):
        rows.append([title_of(cell), code, str(len(g)), pct1(np.mean([r["hit"] for r in g])),
                     f"{np.mean([r['recall'] for r in g]):.4f}", f"{np.mean([r['p'] for r in g]):.2f}",
                     f"{np.mean([r['charged'].get('samples', 0) for r in g]) / 1e6:.2f}",
                     f"{sum(r['below'] for r in g)}/{sum(r['windows'] for r in g)}"])
    return write_table(rows, ["cell", "shell code", "runs", "hit rate", "recall of hits", "p", "sample MB", "windows below T"], out,
                       "table_shell_codes")


def table_overhead(recs, out):
    """Lookup stage split (timed runs, ms), exchange wall time per batch and per changed entry (insert or delete)."""
    rows = []
    for r in recs:
        if "stage_ms" not in r:
            continue
        ex = float(np.sum(r["ex_wall_s"]))
        per = 1e3 * ex / r["ex_changed"] if r["ex_changed"] else float("nan")
        rows.append([title_of(r["cell"]), r["arm"], f"{r['decision_mean_ms']:.2f}", f"{r['decision_p99_ms']:.2f}"]
                    + [f"{r['stage_ms'].get(k, 0.0):.3f}" for k in D.STAGES]
                    + [f"{ex / max(r['batches'], 1):.2f}", f"{per:.2f}"])
    return write_table(rows, ["cell", "arm", "decision mean ms", "p99 ms"] + [f"{k} ms" for k in D.STAGES]
                       + ["exchange s/batch", "exchange ms/changed entry"], out, "table_overhead")


def table_update_cost(recs, out):
    """Cost of applying data updates per run (cost.updates records): batches, events, CPU seconds, microseconds per event."""
    rows = []
    for r in recs:
        u = r["updates"]
        if not u:
            continue
        events, cpu = sum(x["events"] for x in u), sum(x["cpu_s"] for x in u)
        rows.append([title_of(r["cell"]), r["arm"], str(r["seed"]), str(len(u)), str(events), f"{cpu:.1f}", f"{1e6 * cpu / events:.1f}"])
    return write_table(rows, ["cell", "arm", "seed", "update batches", "update events", "CPU s", "us per event"], out,
                       "table_update_cost")


# ---- figures ---------------------------------------------------------------------------------------------------------------
def fig_hitrate(recs, baselines, out, arm="final"):
    """Hit rate against cache size (top) and recall of hits (strip), ReCal from runs, baselines from a table."""
    ours = [r for r in D.seed_mean([r for r in recs if not r["timed"] and r["arm"] == arm])]
    cells = present({r["cell"] for r in ours})
    fig = plt.figure(figsize=(FULL, 4.0))
    gs = fig.add_gridspec(5, 3, height_ratios=[3, 1.05, 0.62, 3, 1.05], hspace=0.12, wspace=0.2, left=0.06, right=0.995, top=0.93,
                          bottom=0.06)
    for i, cell in enumerate(cells):
        r0 = 0 if i < 3 else 3
        ax, st = fig.add_subplot(gs[r0, i % 3]), fig.add_subplot(gs[r0 + 1, i % 3])
        budgets = sorted({r["budget"] for r in ours if r["cell"] == cell} | {b["budget"] for b in baselines if b["cell"] == cell})
        top = 1.0
        series = {"recal": [(r["budget"], r["hit"], r["recall"], r["recall"] >= T - 1e-9) for r in ours if r["cell"] == cell]}
        for b in baselines:
            if b["cell"] == cell:
                series.setdefault((b["system"], bool(b.get("paper"))), []).append((b["budget"], b["hit"], b["recall"], b["ok"]))
        for key, pts in series.items():
            sk, paper = (key, False) if key == "recal" else key
            lab, col, mk, lw = SYS[sk]
            pts = sorted(pts)
            xs = [budgets.index(p[0]) for p in pts]
            ls = (0, (4, 2)) if paper else "-"
            ax.plot(xs, [100 * p[1] for p in pts], color=col, ls=ls, lw=lw, zorder=3 if sk == "recal" else 2)
            st.plot(xs, [p[2] for p in pts], color=col, ls=ls, lw=0.6, alpha=0.6)
            for x, p in zip(xs, pts):
                fc = col if p[3] else "white"
                ax.plot(x, 100 * p[1], marker=mk, ms=3.6, mfc=fc, mec=col, mew=0.9, ls="none", zorder=5 if sk == "recal" else 4)
                st.plot(x, p[2], marker=mk, ms=2.8, mfc=fc, mec=col, mew=0.8, ls="none")
                top = max(top, 100 * p[1])
        ax.set_ylim(0, top * 1.12)
        P.cat_x(ax, [f"{100 * b:g}%" for b in budgets])
        ax.tick_params(labelbottom=False)
        P.style_ax(ax, title_of(cell))
        st.axhline(T, color="black", lw=0.6)
        st.set_ylim(0, 1.05)
        st.set_yticks([0, 0.5, 0.9])
        st.set_yticklabels(["0", ".5", ".9"])
        P.cat_x(st, [f"{100 * b:g}%" for b in budgets])
        st.grid(alpha=0.3)
        if i % 3 == 0:
            ax.set_ylabel("hit rate (%)")
            st.set_ylabel("recall\nof hits")
        if i >= 3:
            st.set_xlabel(XCACHE)
    P.legend_top(fig, [handle(k) for k in ("recal", "aker", "prox", "qvcache")] + [Line2D([], [], **P.HOLLOW)], ncol=5)
    P.save(fig, out, "hitrate")


def speedups(perf, metric):
    """cell -> budget -> arm -> speedup over DiskANN alone ('none'), latency (none/arm) or throughput (arm/none)."""
    out = defaultdict(lambda: defaultdict(dict))
    for cell, bs in by_cell_budget([r for r in perf if r["arm"] != "phi"]).items():
        for b, arms in bs.items():
            base = arms.get("none")
            if base is None:
                continue
            for arm, r in arms.items():
                if arm == "none":
                    continue
                if metric == "latency" and "lat_ms" in r:
                    out[cell][b][arm] = base["lat_ms"] / r["lat_ms"]
                elif metric == "throughput" and "qps" in r and "qps" in base:
                    out[cell][b][arm] = r["qps"] / base["qps"]
    return out


def fig_perf(perf, out, metric):
    """Speedup over DiskANN alone with the equal-memory node cache (phi = 0) next to ReCal (phi = 1)."""
    sp = speedups(perf, metric)
    cells = present(sp)
    fig, axes = grid(2, 3, 3.1)
    ax_of = cell_axes(axes, cells)
    hits = {(r["cell"], r["budget"]): r["hit"] for r in perf if r["arm"] == "ours" and "hit" in r}
    for i, cell in enumerate(cells):
        ax = ax_of[cell]
        bs = sorted(sp[cell])
        ax.axhline(1.0, color="0.45", ls="--", lw=0.8)
        vals = [1.0]
        for arm, sk in ARMS:
            pts = [(j, sp[cell][b][arm]) for j, b in enumerate(bs) if arm in sp[cell][b]]
            if pts:
                lab, col, mk, lw = SYS[sk]
                ax.plot(*zip(*pts), color=col, marker=mk, lw=lw, zorder=3 if sk == "recal" else 2)
                vals += [p[1] for p in pts]
        if metric == "latency":
            free = [(j, 1 / (1 - hits[(cell, b)])) for j, b in enumerate(bs) if (cell, b) in hits and hits[(cell, b)] < 1]
            if free:
                ax.plot(*zip(*free), color=SYS["recal"][1], ls=":", lw=1.0)
                vals += [p[1] for p in free]
        ax.set_ylim(min(vals) * 0.9, max(vals) * 1.12)
        P.cat_x(ax, [f"{100 * b:g}%" for b in bs])
        P.style_ax(ax, title_of(cell))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
        if i % 3 == 0:
            ax.set_ylabel("speedup")
        if i >= 3:
            ax.set_xlabel(XCACHE)
    hs = [Line2D([], [], color="0.45", ls="--", lw=0.8, label="DiskANN alone")] + [handle(k) for _, k in ARMS]
    if metric == "latency":
        hs.append(Line2D([], [], color=SYS["recal"][1], ls=":", lw=1.0, label="ReCal if deciding and serving cost nothing"))
    P.legend_top(fig, hs)
    P.save(fig, out, metric)


def perf_flags(perf, out, margin=0.10):
    """Cells and budgets where the node cache beats ReCal or comes within `margin` of it (latency and throughput)."""
    rows = []
    for metric in ("latency", "throughput"):
        for cell, bs in speedups(perf, metric).items():
            for b, arms in sorted(bs.items()):
                if "ours" in arms and "node" in arms:
                    ratio = arms["node"] / arms["ours"]
                    flag = "node wins" if ratio > 1 else "within 10%" if ratio >= 1 - margin else ""
                    rows.append([title_of(cell), f"{100 * b:g}%", metric, f"{arms['ours']:.2f}", f"{arms['node']:.2f}", f"{ratio:.2f}", flag])
    return write_table(rows, ["cell", "cache", "metric", "ReCal x", "node cache x", "node / ReCal", "flag"], out, "table_node_cache_flags")


def fig_phi(perf, out):
    """Speedup against the share phi of the extra memory given to ReCal (rest to the node cache), best phi marked."""
    phis = [r for r in perf if r["arm"] == "phi"]
    base = {r["cell"]: r for r in perf if r["arm"] == "none"}
    cells = present({r["cell"] for r in phis})
    fig, axes = grid(2, 3, 3.1)
    ax_of = cell_axes(axes, cells)
    for i, cell in enumerate(cells):
        ax = ax_of[cell]
        rs = sorted([r for r in phis if r["cell"] == cell], key=lambda r: r["phi"])
        ax.axhline(1.0, color="0.45", ls="--", lw=0.8)
        for metric, col, ls in (("lat_ms", SYS["recal"][1], "-"), ("qps", "#0072B2", "-")):
            if metric not in rs[0] or metric not in base[cell]:
                continue
            ys = [base[cell][metric] / r[metric] if metric == "lat_ms" else r[metric] / base[cell][metric] for r in rs]
            ax.plot([r["phi"] for r in rs], ys, color=col, marker="o", lw=1.1, ls=ls)
            j = int(np.argmax(ys))
            ax.plot(rs[j]["phi"], ys[j], marker="*", ms=9, color=col, mec="black", mew=0.5, ls="none", zorder=5)
        ax.set_xticks([r["phi"] for r in rs])
        P.style_ax(ax, title_of(cell))
        if i % 3 == 0:
            ax.set_ylabel("speedup")
        if i >= 3:
            ax.set_xlabel("phi: share of the extra memory kept by ReCal")
    hs = [Line2D([], [], color=SYS["recal"][1], marker="o", lw=1.1, label="latency"),
          Line2D([], [], color="#0072B2", marker="o", lw=1.1, label="throughput"),
          Line2D([], [], color="0.3", marker="*", ms=8, ls="none", label="best phi")]
    P.legend_top(fig, hs)
    P.save(fig, out, "phi")


def lance_speedups(r):
    """(rule, sync) speedup over the backend's normal query for one record."""
    base = r["normal_ms"]
    rule = miss_fetch.composed_ms(r["hit"], r["cache_ms"], r["normal_ms"], r["deep_ms"], "auto")
    sync = miss_fetch.composed_ms(r["hit"], r["cache_ms"], r["normal_ms"], r["deep_ms"], "sync")
    return base / rule, base / sync


def fig_lance(recs, out):
    """LanceDB: ReCal under the miss rule (solid) and with synchronous deep-list fetches (dotted)."""
    cells = present({r["cell"] for r in recs})
    fig, axes = grid(2, 3, 3.1)
    ax_of = cell_axes(axes, cells)
    col = SYS["recal"][1]
    for i, cell in enumerate(cells):
        ax = ax_of[cell]
        rs = sorted([r for r in recs if r["cell"] == cell], key=lambda r: r["budget"])
        sp = [lance_speedups(r) for r in rs]
        xs = range(len(rs))
        ax.axhline(1.0, color="0.45", ls="--", lw=0.8)
        ax.plot(xs, [s[0] for s in sp], color=col, marker="o", lw=1.6, zorder=3)
        ax.plot(xs, [s[1] for s in sp], color=col, ls=":", lw=1.2, zorder=2)
        P.cat_x(ax, [f"{100 * r['budget']:g}%" for r in rs])
        P.style_ax(ax, title_of(cell) + (" (sync)" if rs and miss_fetch.mode(rs[0]["normal_ms"], rs[0]["deep_ms"]) == "sync" else ""))
        if i % 3 == 0:
            ax.set_ylabel("speedup")
        if i >= 3:
            ax.set_xlabel(XCACHE)
    hs = [Line2D([], [], color="0.45", ls="--", lw=0.8, label="LanceDB alone"),
          Line2D([], [], color=col, marker="o", lw=1.6, label="ReCal, background rule"),
          Line2D([], [], color=col, ls=":", lw=1.2, label="ReCal, synchronous deep list")]
    P.legend_top(fig, hs)
    P.save(fig, out, "lance")


def fig_model(recs, out):
    """Audited estimate of recall of hits against its measured value (against the labels), one point per 5,000-query window."""
    cells = present({r["cell"] for r in recs})
    fig, axes = grid(2, 3, 3.3)
    ax_of = cell_axes(axes, cells)
    for i, cell in enumerate(cells):
        ax = ax_of[cell]
        pts = np.array([(w["audited"], w["recall"]) for r in recs if r["cell"] == cell for w in r["series"]
                        if not np.isnan(w["audited"])])
        lo = min(T - 0.02, float(pts.min()) - 0.01) if len(pts) else T - 0.05
        hi = max(float(pts.max()) + 0.01, T + 0.03) if len(pts) else 1.0
        ax.plot([lo, hi], [lo, hi], color="0.4", lw=0.7)
        ax.axhline(T, color="black", lw=0.5)
        ax.axvline(T, color="black", lw=0.5)
        if len(pts):
            ax.plot(pts[:, 0], pts[:, 1], "o", ms=2.6, color=SYS["recal"][1], alpha=0.6, mew=0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        P.style_ax(ax, title_of(cell))
        if i % 3 == 0:
            ax.set_ylabel("measured recall of hits")
        if i >= 3:
            ax.set_xlabel("audited estimate")
    P.save(fig, out, "model")


def fig_ablation(recs, out, base_arm, arms=None):
    """Change in hit rate (points) against the base arm, per cell; hollow bars: recall of hits below T on some seed."""
    sm = D.seed_mean([r for r in recs if not r["timed"]])
    cells = present({r["cell"] for r in sm})
    arms = arms or sorted({r["arm"] for r in sm} - {base_arm})
    fig, axes = grid(2, 3, 3.1)
    ax_of = cell_axes(axes, cells)
    palette = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#999999"]
    for i, cell in enumerate(cells):
        ax = ax_of[cell]
        base = next((r for r in sm if r["cell"] == cell and r["arm"] == base_arm), None)
        for j, arm in enumerate(arms):
            r = next((r for r in sm if r["cell"] == cell and r["arm"] == arm), None)
            if base is None or r is None:
                continue
            ok = r["min_recall"] >= T
            ax.bar(j, 100 * (r["hit"] - base["hit"]), color=palette[j % 8] if ok else "white", edgecolor=palette[j % 8], lw=0.9)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms, rotation=45, ha="right", fontsize=5.5)
        P.style_ax(ax, title_of(cell))
        if i % 3 == 0:
            ax.set_ylabel(f"hit rate vs {base_arm} (points)")
    P.save(fig, out, "ablation")


def series_records(recs, arms=None):
    """Flatten runs to (cell, arm, t, hit, recall) windows."""
    out = []
    for r in recs:
        if r["timed"] or (arms and r["arm"] not in arms):
            continue
        out += [dict(cell=r["cell"], arm=r["arm"], seed=r["seed"], **w) for w in r["series"]]
    return out


def fig_series(series, out, name, ylabel_prefix="", mark_t=None):
    """Windowed hit rate (top) and recall of hits (bottom) over the stream, one column per cell, one line per arm."""
    cells = present({s["cell"] for s in series})
    arms = sorted({s["arm"] for s in series})
    if not series:
        raise SystemExit(f"no windows to draw for {name}: check --arms against the run names")
    fig, axes = plt.subplots(2, max(len(cells), 1), figsize=(FULL, 3.4), squeeze=False, sharex="col")
    fig.subplots_adjust(left=0.07, right=0.995, top=0.88, bottom=0.1, wspace=0.25, hspace=0.12)
    palette = ["#D55E00", "#0072B2", "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#999999", "#F0E442"]
    for i, cell in enumerate(cells):
        top, bot = axes[0, i], axes[1, i]
        for j, arm in enumerate(arms):
            pts = sorted((s["t"], s["hit"], s["recall"]) for s in series if s["cell"] == cell and s["arm"] == arm)
            if pts:
                t, h, r = zip(*pts)
                top.plot(t, [100 * x for x in h], color=palette[j % 8], lw=1.0)
                bot.plot(t, r, color=palette[j % 8], lw=1.0)
        bot.axhline(T, color="black", lw=0.5)
        if mark_t is not None:
            for ax in (top, bot):
                ax.axvline(mark_t, color="0.5", ls="--", lw=0.7)
        P.style_ax(top, title_of(cell))
        bot.grid(alpha=0.3)
        bot.set_xlabel("queries")
        if i == 0:
            top.set_ylabel(f"{ylabel_prefix}hit rate (%)")
            bot.set_ylabel("recall of hits")
    P.legend_top(fig, [Line2D([], [], color=palette[j % 8], lw=1.2, label=a) for j, a in enumerate(arms)])
    P.save(fig, out, name)


def fig_scaling(recs, out):
    """Hit rate against database size, one panel per cache size, one line per system."""
    budgets = sorted({r["budget"] for r in recs})
    fig, axes = plt.subplots(1, len(budgets), figsize=(FULL * min(1.0, 0.5 * len(budgets)), 2.2), squeeze=False)
    fig.subplots_adjust(left=0.1, right=0.995, top=0.82, bottom=0.2, wspace=0.25)
    for ax, b in zip(axes.ravel(), budgets):
        for key in ("recal", "aker", "prox", "qvcache"):
            pts = sorted((r["size"], 100 * r["hit"]) for r in recs if r["budget"] == b and r["system"] == key)
            if pts:
                lab, col, mk, lw = SYS[key]
                ax.plot(*zip(*pts), color=col, marker=mk, lw=lw)
        ax.set_xscale("log")
        P.style_ax(ax, f"cache {100 * b:g}%")
        ax.set_xlabel("database size (vectors)")
    axes[0, 0].set_ylabel("hit rate (%)")
    P.legend_top(fig, [handle(k) for k in ("recal", "aker", "prox", "qvcache")])
    P.save(fig, out, "scaling")


def fig_tk(recs, out):
    """Hit rate against the target T (top row) and against k (bottom row), one column per cell."""
    fig, axes = plt.subplots(2, 6, figsize=(FULL, 2.9), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.86, bottom=0.12, wspace=0.35, hspace=0.5)
    for row, (kind, xl) in enumerate((("t", "target T"), ("k", "k"))):
        cells = present({r["cell"] for r in recs if r["kind"] == kind})
        for j in range(6):
            ax = axes[row, j]
            if j >= len(cells):
                ax.set_visible(False)
                continue
            for key in ("recal", "aker", "prox", "qvcache"):
                pts = sorted((r["value"], 100 * r["hit"]) for r in recs if r["kind"] == kind and r["cell"] == cells[j]
                             and r["system"] == key)
                if pts:
                    lab, col, mk, lw = SYS[key]
                    ax.plot(*zip(*pts), color=col, marker=mk, lw=lw)
            if kind == "k":
                ax.set_xscale("log")
            P.style_ax(ax, SHORT[cells[j]])
            ax.set_xlabel(xl)
            if j == 0:
                ax.set_ylabel("hit rate (%)")
    P.legend_top(fig, [handle(k) for k in ("recal", "aker", "prox", "qvcache")])
    P.save(fig, out, "tk")


# ---- command line ----------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["hitrate", "latency", "throughput", "node_flags", "phi", "lance", "model", "ablation", "drift",
                                     "updates", "scaling", "tk", "guarantee", "shell_codes", "overhead", "update_cost"])
    ap.add_argument("--runs", type=Path, help="directory of <cell>_<arm>_s<seed>/ogreedy.json runs")
    ap.add_argument("--table", type=Path, help="JSON table (perf, baseline, lance, scaling or tk records)")
    ap.add_argument("--baselines", type=Path, help="hitrate: JSON table of baseline records")
    ap.add_argument("--arm", default="final", help="hitrate, guarantee: arm of ReCal's runs; ablation: base arm")
    ap.add_argument("--arms", nargs="*", help="runs to draw (ablation, drift, updates)")
    ap.add_argument("--mark-t", type=int, help="drift, updates: query index of the change")
    ap.add_argument("--out", type=Path, default=Path("final_figs"))
    a = ap.parse_args()
    recs = D.collect(a.runs) if a.runs else None
    tab = D.load_json(a.table) if a.table else None
    w = a.what
    if w == "hitrate":
        fig_hitrate(recs, D.load_json(a.baselines) if a.baselines else [], a.out, a.arm)
    elif w in ("latency", "throughput"):
        fig_perf(tab, a.out, w)
    elif w == "node_flags":
        perf_flags(tab, a.out)
    elif w == "phi":
        fig_phi(tab, a.out)
    elif w == "lance":
        fig_lance(tab, a.out)
    elif w == "model":
        fig_model(recs, a.out)
    elif w == "ablation":
        fig_ablation(recs, a.out, a.arm, a.arms)
    elif w in ("drift", "updates"):
        fig_series(series_records(recs, a.arms), a.out, w, mark_t=a.mark_t)
    elif w == "scaling":
        fig_scaling(tab, a.out)
    elif w == "tk":
        fig_tk(tab, a.out)
    elif w == "guarantee":
        table_guarantee(recs, a.out, a.arm if a.arm != "final" else None)
    elif w == "shell_codes":
        table_shell_codes(recs, a.out)
    elif w == "overhead":
        table_overhead(recs, a.out)
    elif w == "update_cost":
        table_update_cost(recs, a.out)


if __name__ == "__main__":
    main()
