#!/usr/bin/env python3
"""Paper figures from the final results (ours only).

  .venv-core/bin/python paper_figs_ours.py [--out DIR] [--only hitrate ...]

Writes DIR/eval_<name>.pdf, .png and the plotted numbers as eval_<name>.csv.
Result files are fetched once from S3 into cache/obj (read-only).
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

import data as D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
from figstyle import (COL, FULL, HOLLOW, SHORT, SYS, T, TOL, XCACHE, Line2D, cat_x, fig_xlabel, handle,  # noqa: F401
                      legend_top, log_ticks, pct, plt, save, style_ax, write_csv)

OUT = Path(__file__).resolve().parent / "out"
XHANDLE = Line2D([], [], marker="x", color="black", ls="none", ms=5, label="no setting meets the target")
NODE_COL = "#7f7f7f"
NODE_HANDLE = Line2D([], [], color=NODE_COL, marker="P", lw=1.0, ms=3.6, label="DiskANN node cache (same budget)")
SYSTEMS = (("recal", "ReCal"), ("aker", "Aker"), ("prox", "Proximity+"), ("qvcache", "QVCache"))


def hit_ret(cell, ds, b):
    """{system: (hit, recall of hits)}; ReCal is the mean of three seeds"""
    r = D.recal_untimed(ds, cell, b)
    res = {"recal": (float(np.mean([x["hit"] for x in r])), float(np.mean([x["ret"] for x in r])))}
    for key, mode in (("aker", "aker"), ("prox", "prox")):
        _, s = D.baseline_timed(ds, cell, b, mode)
        if s:
            res[key] = (s["hit"], s["ret"])
            if D.unmet(s["ret"]):
                res[f"{key}_unmet_recall"] = s["ret"]
    q = D.qv_final(cell, b)
    if q:
        res["qvcache"] = (q["hit"], q["ret"])
        if not q["meets"]:
            res["qvcache_unmet_recall"] = q["ret"]
    return res


def ok(sk, ret):
    return ret >= (T - 1e-9 if sk == "recal" else T - TOL)


def fig_hitrate(out):
    """hit rate against cache size at T = 0.9; strip: recall of hits"""
    fig = plt.figure(figsize=(FULL, 4.0))
    gs = fig.add_gridspec(5, 3, height_ratios=[3, 1.05, 0.62, 3, 1.05], hspace=0.12, wspace=0.2, left=0.06,
                          right=0.995, top=0.93, bottom=0.06)
    rows = []
    hollow = False
    for i, (title, cell, ds) in enumerate(D.PANELS):
        budgets = D.BUDGETS[cell]
        data = {b: hit_ret(cell, ds, b) for b in budgets}
        r0 = 0 if i < 3 else 3
        ax, st = fig.add_subplot(gs[r0, i % 3]), fig.add_subplot(gs[r0 + 1, i % 3])
        top = 1.0
        for sk, _ in SYSTEMS:
            lab, col, mk, lw = SYS[sk]
            pts = [(j, data[b][sk]) for j, b in enumerate(budgets) if sk in data[b]]
            if not pts:
                continue
            ax.plot([j for j, _ in pts], [100 * p[0] for _, p in pts], color=col, lw=lw, zorder=3 if sk == "recal" else 2)
            st.plot([j for j, _ in pts], [p[1] for _, p in pts], color=col, lw=0.6, alpha=0.6)
            for j, p in pts:
                f = ok(sk, p[1])
                hollow = hollow or not f
                ax.plot(j, 100 * p[0], marker=mk, ms=3.6, mfc=col if f else "white", mec=col, mew=0.9, ls="none", zorder=4)
                st.plot(j, p[1], marker=mk, ms=2.8, mfc=col if f else "white", mec=col, mew=0.8, ls="none")
                unmet = f"{sk}_unmet_recall" in data[budgets[j]]
                if unmet:
                    ax.plot(j, 100 * p[0], marker="x", ms=5.5, mec="black", mew=0.8, ls="none", zorder=5)
                    st.plot(j, p[1], marker="x", ms=4.5, mec="black", mew=0.7, ls="none", zorder=5)
                top = max(top, 100 * p[0])
                rows.append([cell, budgets[j], sk, round(100 * p[0], 3), round(p[1], 4), int(unmet)])
        ax.set_ylim(0, top * 1.12)
        cat_x(ax, [pct(b) for b in budgets])
        ax.tick_params(labelbottom=False)
        style_ax(ax, title)
        st.axhline(T, color="black", lw=0.6)
        st.set_ylim(0.7, 1.0)
        st.set_yticks([0.7, 0.8, 0.9, 1.0])
        st.set_yticklabels([".7", ".8", ".9", "1"])
        cat_x(st, [pct(b) for b in budgets])
        st.grid(alpha=0.3)
        if i % 3 == 0:
            ax.set_ylabel("hit rate (%)")
            st.set_ylabel("recall\nof hits")
        if i >= 3:
            st.set_xlabel(XCACHE)
    legend_top(fig, [handle(k) for k, _ in SYSTEMS] + ([Line2D([], [], **HOLLOW)] if hollow else []) +
               [Line2D([], [], marker="x", color="black", ls="none", ms=5, label="no setting meets the target")], ncol=6)
    save(fig, out, "hitrate")
    write_csv(out, "hitrate", ["cell", "budget", "system", "hit_pct", "recall_of_hits", "no_setting_meets_target"], rows)


def fig_latency(out):
    """speedup in mean single-client latency over DiskANN alone (composed: cache path plus misses at the alone-latency)"""
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.1))
    fig.subplots_adjust(left=0.07, right=0.995, top=0.9, bottom=0.08, wspace=0.22, hspace=0.42)
    rows = []
    for i, (title, cell, ds) in enumerate(D.PANELS):
        ax = axes.ravel()[i]
        bs = D.BUDGETS[cell]
        data = {b: D.latency_cell(ds, cell, b) for b in bs}
        vals = []
        ax.axhline(1.0, color="0.45", ls="--", lw=0.8)
        for sk, _ in SYSTEMS:
            lab, col, mk, lw = SYS[sk]
            pts = [(j, data[b]["alone"]["mean"] / data[b][sk]["mean"]) for j, b in enumerate(bs) if sk in data[b]]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, lw=lw, zorder=3 if sk == "recal" else 2)
                vals += [p[1] for p in pts]
            for j, b in enumerate(bs):
                if sk in data[b]:
                    v = data[b][sk]
                    rows.append([cell, b, sk, round(v["mean"], 3), round(data[b]["alone"]["mean"], 3),
                                 round(data[b]["alone"]["mean"] / v["mean"], 4), round(v["hit"], 4), round(v["ret"], 4)])
        node = [(j, data[b]["alone"]["mean"] / D.node_latency(ds, cell, b)) for j, b in enumerate(bs)
                if D.node_latency(ds, cell, b)]
        if node:
            ax.plot([p[0] for p in node], [p[1] for p in node], color=NODE_COL, marker="P", ms=3.6, lw=1.0, zorder=2)
            vals += [p[1] for p in node]
            rows += [[cell, bs[j], "node", round(data[bs[j]]["alone"]["mean"] / v, 3), round(data[bs[j]]["alone"]["mean"], 3), round(v, 4), "", ""]
                     for j, v in node]
        free = [(j, 1.0 / (1.0 - data[b]["recal"]["hit"])) for j, b in enumerate(bs)]
        ax.plot([p[0] for p in free], [p[1] for p in free], color=SYS["recal"][1], ls=":", lw=1.0)
        vals += [p[1] for p in free]
        log_ticks(ax, min(vals + [1.0]) * 0.9, max(vals) * 1.15)
        cat_x(ax, [pct(b) for b in bs])
        style_ax(ax, title)
        if i % 3 == 0:
            ax.set_ylabel("speedup")
        if i >= 3:
            ax.set_xlabel(XCACHE)
    hs = [Line2D([], [], color="0.45", ls="--", lw=0.8, label="DiskANN alone")] + [handle(k) for k, _ in SYSTEMS] + [NODE_HANDLE] + [
        Line2D([], [], color=SYS["recal"][1], ls=":", lw=1.0, label="ReCal if deciding and serving cost nothing")]
    legend_top(fig, hs)
    save(fig, out, "latency")
    write_csv(out, "latency", ["cell", "budget", "system", "mean_ms", "alone_ms", "speedup", "hit", "recall_of_hits"], rows)


def fig_throughput(out):
    """closed-loop replay throughput (n / wall time; 16 clients, 8 DiskANN processes) relative to DiskANN alone"""
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.1))
    fig.subplots_adjust(left=0.07, right=0.995, top=0.9, bottom=0.08, wspace=0.22, hspace=0.42)
    rows = []
    for i, (title, cell, ds) in enumerate(D.PANELS):
        ax = axes.ravel()[i]
        rp = D.replay_cell(cell, ds)
        bs = [b for b in D.BUDGETS[cell] if f"ours@{b:g}" in rp]
        base = rp["none"][0]
        ax.axhline(1.0, color="0.45", ls="--", lw=0.8)
        vals = [1.0]
        for sk, arm in (("recal", "ours"), ("aker", "aker"), ("prox", "proximity"), ("qvcache", "qvcache")):
            lab, col, mk, lw = SYS[sk]
            pts = [(j, rp[f"{arm}@{b:g}"][0] / base) for j, b in enumerate(bs)
                   if f"{arm}@{b:g}" in rp and f"{sk}_unmet_recall" not in hit_ret(cell, ds, b)]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, lw=lw, zorder=3 if sk == "recal" else 2)
                vals += [p[1] for p in pts]
            for j, b in enumerate(bs):
                if f"{arm}@{b:g}" in rp and f"{sk}_unmet_recall" not in hit_ret(cell, ds, b):
                    q, h = rp[f"{arm}@{b:g}"]
                    rows.append([cell, b, sk, round(q, 3), round(base, 3), round(q / base, 4), round(h, 4)])
        node = [(j, rp[f"node@{b:g}"][0] / base) for j, b in enumerate(bs) if f"node@{b:g}" in rp]
        if node:
            ax.plot([p[0] for p in node], [p[1] for p in node], color=NODE_COL, marker="P", ms=3.6, lw=1.0, zorder=2)
            vals += [p[1] for p in node]
            rows += [[cell, bs[j], "node", round(rp[f"node@{bs[j]:g}"][0], 3), round(base, 3), round(v, 4), round(rp[f"node@{bs[j]:g}"][1], 4)]
                     for j, v in node]
        ax.set_ylim(min(vals) * 0.9, max(vals) * 1.1)
        cat_x(ax, [pct(b) for b in bs])
        style_ax(ax, title)
        lo, hi = ax.get_ylim()
        ticks = [t for t in ax.get_yticks() if lo <= t <= hi]
        if 1.0 not in ticks:
            ax.set_yticks(sorted(ticks + [1.0]))
            ax.set_ylim(lo, hi)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
        if i % 3 == 0:
            ax.set_ylabel("throughput speedup")
        if i >= 3:
            ax.set_xlabel(XCACHE)
    hs = [Line2D([], [], color="0.45", ls="--", lw=0.8, label="DiskANN alone")] + [handle(k) for k, _ in SYSTEMS] + [NODE_HANDLE]
    legend_top(fig, hs)
    save(fig, out, "throughput")
    write_csv(out, "throughput", ["cell", "budget", "system", "qps", "alone_qps", "speedup", "hit"], rows)


def sweep_point(kind, ds, cell, sk, x):
    """(hit, recall of hits) of a system at target T (kind 't') or K (kind 'k')"""
    if kind == "t":
        r = {"recal": lambda: D.recal_t(ds, cell, x), "aker": lambda: D.aker_t(ds, cell, "aker", x),
             "prox": lambda: D.aker_t(ds, cell, "prox", x), "qvcache": lambda: D.qv_variant(ds, cell, t=x)}[sk]()
    else:
        r = {"recal": lambda: D.recal_k(ds, cell, x), "aker": lambda: D.aker_k(ds, cell, "aker", x),
             "prox": lambda: D.aker_k(ds, cell, "prox", x), "qvcache": lambda: D.qv_variant(ds, cell, k=x)}[sk]()
    if not r:
        return None
    miss = sk != "recal" and "unmet" in D.gate(r, x if kind == "t" else 0.9)
    return (r["hit"], r["ret"], miss)


def fig_tsweep(out):
    """hit rate (top) and recall of hits (bottom) against the target T, baselines tuned to each target"""
    fig, axes = plt.subplots(2, 6, figsize=(FULL, 2.6), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.07, right=0.995, top=0.84, bottom=0.12, wspace=0.42, hspace=0.12)
    lows, rows = [], []
    hollow = False
    for c, (title, cell, ds) in enumerate(D.PANELS):
        ax, st = axes[0, c], axes[1, c]
        top = 1.0
        for sk, _ in SYSTEMS:
            lab, col, mk, lw = SYS[sk]
            pts = [(t, sweep_point("t", ds, cell, sk, t)) for t in D.TS]
            pts = [(t, p) for t, p in pts if p]
            if not pts:
                continue
            ax.plot([t for t, _ in pts], [100 * p[0] for _, p in pts], color=col, lw=lw * 0.9, zorder=3 if sk == "recal" else 2)
            st.plot([t for t, _ in pts], [p[1] for _, p in pts], color=col, lw=0.6, alpha=0.7)
            for t, p in pts:
                f = p[1] >= (t if sk == "recal" else t - TOL) - 1e-9
                hollow = hollow or not f
                ax.plot(t, 100 * p[0], marker=mk, ms=2.9, color=col, mfc=col if f else "white", mew=0.8, ls="none")
                st.plot(t, p[1], marker=mk, ms=2.4, color=col, mfc=col if f else "white", mew=0.7, ls="none")
                if p[2]:
                    ax.plot(t, 100 * p[0], marker="x", ms=5, mec="black", mew=0.7, ls="none", zorder=5)
                    st.plot(t, p[1], marker="x", ms=4, mec="black", mew=0.6, ls="none", zorder=5)
                top = max(top, 100 * p[0])
                lows.append(p[1])
                rows.append([cell, D.SWEEP_B[cell], sk, t, round(100 * p[0], 3), round(p[1], 4), int(p[2])])
        st.plot([0.78, 0.97], [0.78, 0.97], color="black", lw=0.6)
        ax.set_ylim(0, top * 1.12)
        st.set_xlim(0.78, 0.97)
        st.set_xticks(D.TS)
        st.set_xticklabels([f"{t:g}".lstrip("0") for t in D.TS])
        ax.grid(alpha=0.3)
        st.grid(alpha=0.3)
        ax.set_title(SHORT[cell] + ", " + pct(D.SWEEP_B[cell]), loc="left", fontweight="bold", fontsize=6.6)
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
    hs = [handle(k) for k, _ in SYSTEMS] + [Line2D([], [], color="black", lw=0.6, label="recall = $T$"), XHANDLE]
    hs += [Line2D([], [], **HOLLOW)] if hollow else []
    legend_top(fig, hs, ncol=6)
    save(fig, out, "tsweep")
    write_csv(out, "tsweep", ["cell", "budget", "system", "T", "hit_pct", "recall_of_hits", "no_setting_meets_target"], rows)


VARYK_CELLS = ["spacev-aker-0.99", "triviaqa-ip-0.6", "medrag-ip-100k"]


def fig_varyk(out):
    """hit rate (top) and recall of hits (bottom) at T = 0.9 against K"""
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 2.3), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.07, right=0.995, top=0.83, bottom=0.13, wspace=0.2, hspace=0.12)
    rows = []
    hollow = False
    panels = {cell: (title, ds) for title, cell, ds in D.PANELS}
    for c, cell in enumerate(VARYK_CELLS):
        title, ds = panels[cell]
        ax, st = axes[0, c], axes[1, c]
        top = 1.0
        for sk, _ in SYSTEMS:
            lab, col, mk, lw = SYS[sk]
            pts = [(j, sweep_point("k", ds, cell, sk, k)) for j, k in enumerate(D.KS)]
            pts = [(j, p) for j, p in pts if p]
            if not pts:
                continue
            ax.plot([j for j, _ in pts], [100 * p[0] for _, p in pts], color=col, lw=lw, zorder=3 if sk == "recal" else 2)
            st.plot([j for j, _ in pts], [p[1] for _, p in pts], color=col, lw=0.6, alpha=0.7)
            for j, p in pts:
                f = ok(sk, p[1])
                hollow = hollow or not f
                ax.plot(j, 100 * p[0], marker=mk, ms=3.4, color=col, mfc=col if f else "white", mew=0.9, ls="none")
                st.plot(j, p[1], marker=mk, ms=2.6, color=col, mfc=col if f else "white", mew=0.8, ls="none")
                if p[2]:
                    ax.plot(j, 100 * p[0], marker="x", ms=5.5, mec="black", mew=0.8, ls="none", zorder=5)
                    st.plot(j, p[1], marker="x", ms=4.5, mec="black", mew=0.7, ls="none", zorder=5)
                top = max(top, 100 * p[0])
                rows.append([cell, D.SWEEP_B[cell], sk, D.KS[j], round(100 * p[0], 3), round(p[1], 4), int(p[2])])
        st.axhline(T, color="black", lw=0.6)
        ax.set_ylim(0, top * 1.12)
        st.set_ylim(0.75, 1.0)
        st.set_yticks([0.8, 0.9, 1.0])
        st.set_yticklabels([".8", ".9", "1"])
        cat_x(st, [str(k) for k in D.KS])
        ax.grid(alpha=0.3)
        st.grid(alpha=0.3)
        ax.set_title(f"{title}, {pct(D.SWEEP_B[cell])}", loc="left", fontweight="bold")
        st.set_xlabel("$K$")
        if c == 0:
            ax.set_ylabel("hit rate (%)")
            st.set_ylabel("recall of hits")
    legend_top(fig, [handle(k) for k, _ in SYSTEMS] + [XHANDLE] + ([Line2D([], [], **HOLLOW)] if hollow else []))
    save(fig, out, "varyk")
    write_csv(out, "varyk", ["cell", "budget", "system", "K", "hit_pct", "recall_of_hits", "no_setting_meets_target"], rows)


LANCE_CELL = {"spacev-aker-0.6": "spacev-aker-0.6", "spacev-aker-0.99": "spacev-aker-0.99", "rc-diffusiondb": "rc-diffusiondb",
              "triviaqa-ip-0.6": "triviaqa-ip-0.6", "triviaqa-ip-0.99": "triviaqa-ip-0.99", "medrag-ip-100k": "medrag-ip-100k"}


def lance_by_cell():
    res = {}
    for r in D.lance_reports():
        b = r["budget"] if r["budget"] is not None else D.SWEEP_B[r["cell"]]
        res[(r["cell"], b)] = r
    return res


def lance_baselines():
    """{(cell, budget): row} of Aker / Proximity+ / QVCache composed in front of LanceDB, scored against LanceDB's answers
    (lance_baselines_final.csv)"""
    import csv
    path = Path(__file__).resolve().parent / "data" / "lance_baselines_final.csv"
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            row = rows.setdefault((r["cell"], float(r["budget"])), {})
            key = r["baseline"]
            row[f"{key}_speedup"] = r["speedup"]
            row[f"{key}_hit"] = r["hit"]
            row[f"{key}_cache_ms"] = r["cache_path_ms"]
            row[f"{key}_recall_vs_lancedb"] = r["recall"]
            row[f"{key}_charge"] = r["charge"]
    return rows


def fig_lance(out):
    """speedup in mean single-client latency over LanceDB alone: ReCal (measured), Aker, Proximity+, QVCache (composed from their timed
    runs with LanceDB's alone latency; points where no setting meets the target are left out)"""
    reports = lance_by_cell()
    base_rows = lance_baselines()
    base_out = []
    fig, axes = plt.subplots(1, 6, figsize=(FULL, 1.55))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.78, bottom=0.2, wspace=0.42)
    rows = []
    hollow = False
    for c, (title, cell, ds) in enumerate(D.PANELS):
        ax = axes[c]
        bs = sorted(b for (cl, b) in reports if cl == cell)
        lab, col, mk, lw = SYS["recal"]
        ax.axhline(1.0, color="0.45", ls="--", lw=0.8)
        pts = [(j, reports[(cell, b)]["speedup_rule"], reports[(cell, b)]["seeds"]["0"]["recall_of_hits"]) for j, b in enumerate(bs)]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=lw * 0.9)
        for j, sp, rec in pts:
            hollow = hollow or rec < T
            ax.plot(j, sp, marker=mk, ms=2.8, color=col, mfc=col if rec >= T else "white", mew=0.8, ls="none")
        base_vals = []
        for key in ("aker", "prox", "qvcache"):
            bl, bc, bm, bw = SYS[key]
            bp = []
            for j, b in enumerate(bs):
                br = base_rows.get((cell, b))
                if br is None:
                    continue
                rec = float(br[f"{key}_recall_vs_lancedb"])
                unmet = rec < round(T - TOL, 6)
                # misses cost the normal query of the session that timed ReCal at this point
                nrm = reports[(cell, b)]["normal_ms"]
                sp = nrm / (float(br[f"{key}_cache_ms"]) + (1 - float(br[f"{key}_hit"])) * nrm)
                base_out.append([cell, b, key, round(sp, 3), round(rec, 4), int(unmet)])
                if not unmet:
                    bp.append((j, sp))
            if bp:
                ax.plot([q[0] for q in bp], [q[1] for q in bp], color=bc, marker=bm, ms=2.4, lw=bw * 0.8, zorder=2)
                base_vals += [q[1] for q in bp]
        for b in bs:
            r = reports[(cell, b)]
            rows.append([cell, b, round(r["hit_rate"], 4), round(r["seeds"]["0"]["recall_of_hits"], 4), round(r["cache_ms"], 3),
                         round(r["normal_ms"], 2), round(r["deep_ms"], 2), r["rule"], round(r["composed_ms_rule"], 2),
                         round(r["speedup_rule"], 3), round(r["composed_ms_sync"], 2), round(r["speedup_sync"], 3),
                         round(r["composed_ms_background"], 2), round(r["speedup_background"], 3)])
        vals = [p[1] for p in pts] + base_vals + [1.0]
        ax.set_ylim(min(vals) * 0.9, max(vals) * 1.12)
        ax.set_xticks(range(len(bs)))
        ax.set_xticklabels([pct(b) for b in bs], fontsize=5.6)
        ax.set_xlim(-0.35, len(bs) - 0.65)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
        ax.tick_params(axis="y", labelsize=5.8)
        ax.grid(alpha=0.3)
        ax.set_title(SHORT[cell], fontsize=6.6, loc="left", fontweight="bold")
        lo, hi = ax.get_ylim()
        ticks = [t for t in ax.get_yticks() if lo <= t <= hi]
        if 1.0 not in ticks:
            ax.set_yticks(sorted(ticks + [1.0]))
            ax.set_ylim(lo, hi)
        if c == 0:
            ax.set_ylabel("speedup")
    fig_xlabel(fig, XCACHE, axes)
    hs = [Line2D([], [], color="0.45", ls="--", lw=0.8, label="LanceDB alone")] + [handle(k) for k, _ in SYSTEMS]
    hs += [Line2D([], [], **HOLLOW)] if hollow else []
    legend_top(fig, hs, ncol=6)
    save(fig, out, "lance")
    write_csv(out, "lance_baselines", ["cell", "budget", "system", "speedup", "recall_vs_lancedb", "no_setting_meets_target"], base_out)
    write_csv(out, "lance", ["cell", "budget", "hit", "recall_of_hits", "cache_ms", "lance_normal_ms", "lance_deep_ms", "rule",
                             "composed_ms_rule", "speedup_rule", "composed_ms_sync", "speedup_sync", "composed_ms_background",
                             "speedup_background"], rows)


def fig_backend_latency(out):
    """speedup in mean latency against the backend's latency per query (cache 1%; MedRAG-Zipf 0.1%); DiskANN and LanceDB marked"""
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
    reports = lance_by_cell()
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.2), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.88, bottom=0.11, wspace=0.2, hspace=0.32)
    Ls = np.logspace(0, 4, 200)
    rows = []
    for i, (title, cell, ds) in enumerate(D.PANELS):
        ax = axes.ravel()[i]
        b = D.SWEEP_B[cell]
        data = D.latency_cell(ds, cell, b)
        vals = []
        marks = {}
        for sk, _ in SYSTEMS:
            if sk not in data:
                continue
            lab, col, mk, lw = SYS[sk]
            dt, hit = data[sk]["dt"], data[sk]["hit"]
            sp = Ls / (dt + (1 - hit) * Ls)
            ax.plot(Ls, sp, color=col, lw=lw, zorder=3 if sk == "recal" else 2)
            vals += list(sp)
            if sk == "recal":
                for name, lv, m in (("DiskANN", data["alone"]["mean"], "o"), ("LanceDB on S3", reports[(cell, b)]["normal_ms"], "*")):
                    ax.plot([lv], [lv / (dt + (1 - hit) * lv)], m, color="0.15", mfc="white", mew=0.8,
                            ms=4.2 if m != "*" else 6.0, zorder=5)
                    marks[name] = lv
            rows.append([cell, b, sk, round(dt, 4), round(hit, 4)])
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
    hs = [handle(k, marker=False) for k, _ in SYSTEMS] + [
        Line2D([], [], marker=m, ls="none", color="0.15", mfc="white", mew=0.8, ms=4.2 if m != "*" else 6.0, label=lab)
        for m, lab in (("o", "DiskANN"), ("*", "LanceDB on S3"))]
    legend_top(fig, hs, ncol=3)
    save(fig, out, "backend_latency")
    write_csv(out, "backend_latency", ["cell", "budget", "system", "cache_path_ms", "hit"], rows)


def fig_drift(out):
    """hit rate per batch of 1,000 queries and recall of hits per 5,000-query window, around workload shifts"""
    import drift as R
    fig, axes = plt.subplots(2, 4, figsize=(FULL, 2.85), sharex="col", gridspec_kw={"height_ratios": [1.15, 1]})
    fig.subplots_adjust(left=0.075, right=0.995, top=0.8, bottom=0.12, wspace=0.24, hspace=0.14)
    rows = []
    for c, (title, cell) in enumerate(R.CELLS):
        ser, starts, oracle, _ = R.series(cell)
        for sk, key in (("recal", "recal"), ("aker", "aker"), ("prox", "prox"), ("qvcache", "qvcache")):
            lab, col, mk, lw = SYS[sk]
            v = ser[key]
            lw = lw * 0.8
            z = 3 if sk == "recal" else 2
            axes[0, c].plot(v["t"] / 1000, 100 * v["hit"], color=col, lw=lw, zorder=z)
            rows += [[cell, "hit_pct_batch", sk, int(t), round(100 * h, 3), int(n)] for t, h, n in zip(v["t"], v["hit"], v["n"])]
            w = R.windowed(v)
            axes[1, c].plot([x[0] / 1000 for x in w], [x[1] for x in w], color=col, lw=lw * 0.9, marker="o", ms=1.8, zorder=z)
            rows += [[cell, "recall_window_5000", sk, int(x[0]), round(float(x[1]), 4), int(x[2])] for x in w]
        for k_, o in oracle.items():
            p = 0 if k_ == "A" else 1
            xx = (starts[p] + o["t"])
            m = xx <= (starts[p + 1] if p + 1 < len(starts) else 1e12)
            axes[0, c].plot(xx[m] / 1000, 100 * o["hit"][m], color="black", lw=0.7, alpha=0.8, zorder=1)
        for k in range(2):
            for s0 in starts[1:]:
                axes[k, c].axvline(s0 / 1000, color="0.2", ls=":", lw=0.7)
            axes[k, c].grid(alpha=0.3)
        axes[1, c].axhline(T, color="red", lw=0.6, ls="--")
        axes[1, c].set_ylim(0.84, 1.01)
        axes[0, c].set_ylim(bottom=0)
        axes[0, c].set_title(title, loc="left", fontweight="bold")
        axes[1, c].set_xlabel("query (thousands)")
    axes[0, 0].set_ylabel("hit rate (%)")
    axes[1, 0].set_ylabel("recall of hits")
    hs = [handle(k, marker=False) for k, _ in SYSTEMS] + [
        Line2D([], [], color="black", lw=0.7, label="ReCal on a fresh cache of each phase"),
        Line2D([], [], color="0.2", ls=":", lw=0.7, label="workload shift")]
    legend_top(fig, hs, ncol=3)
    save(fig, out, "drift")
    write_csv(out, "drift", ["cell", "kind", "series", "query_index_end", "value", "queries"], rows)


UPD_COLS = [("SPACEV, burst", "spacev-aker-0.6", "spacev", "burst"), ("TriviaQA, burst", "triviaqa-ip-0.6", "triviaqa-medrag", "burst"),
            ("SPACEV, gradual", "spacev-aker-0.6", "spacev", "gradual"),
            ("TriviaQA, gradual", "triviaqa-ip-0.6", "triviaqa-medrag", "gradual")]


PLOTTED_FIELD = {}
UPD_SEEDS = (0, 1)


def upd_series(log, rkey="served_retention_sum"):
    t = np.array([b["t"] for b in log])
    sv = np.array([b["served"] for b in log], dtype=float)
    rs = np.array([b[rkey] for b in log])
    n = np.array([b["n"] for b in log], dtype=float)
    held = np.array([bool(b.get("held")) for b in log])
    ret = np.where(sv >= 20, rs / np.maximum(sv, 1), np.nan)
    debt, d_ = [], 0.0
    for i in range(len(t)):
        d_ = max(0.0, d_ + T * sv[i] - rs[i])
        debt.append(d_)
        if held[i]:
            d_ = 0.0
    ev = [b["t"] for b in log if b.get("events")]
    return t, 100 * sv / n, ret, np.array(debt), (ev[0] if ev else None)


def upd_arm(sub, cell, sched, stem):
    """series of one arm: ReCal arms are the mean of seeds UPD_SEEDS, Aker and Proximity+ one run; None if missing"""
    base = stem in ("aker", "prox")
    runs = [D.upd_base(sub, cell, sched, stem)] if base else [D.upd_recal(sub, cell, sched, stem, sd) for sd in UPD_SEEDS]
    if not all(runs):
        return None
    rkey = "served_retention_backend_sum" if base else "served_retention_sum"
    PLOTTED_FIELD[(cell, sched, stem)] = rkey
    ser = [upd_series(r["log"], rkey) for r in runs]
    hit, ret, debt = (np.mean([x[i] for x in ser], axis=0) for i in (1, 2, 3))
    return ser[0][0], hit, ret, debt, ser[0][4], runs[0]


UPD_LINES = [("debt", "ReCal", SYS["recal"][1], "-", 1.3), ("none", "ReCal without budget B", "#7f7f7f", "-", 0.8),
             ("frozen", "ReCal with the threshold frozen", "#b0b0b0", ":", 0.9),
             ("aker", "Aker", SYS["aker"][1], "-", 0.9), ("prox", "Proximity+", SYS["prox"][1], "-", 0.9)]


def fig_updates(out):
    """informed data changes: per batch hit rate, recall of hits and debt, burst and gradual"""
    lines = UPD_LINES
    rows_lab = ["hit rate (%)", "recall of hits", "debt"]
    fig, axes = plt.subplots(3, 4, figsize=(FULL, 3.7), sharex="col")
    fig.subplots_adjust(left=0.075, right=0.995, top=0.87, bottom=0.08, wspace=0.26, hspace=0.14)
    rows = []
    for c, (title, cell, sub, sched) in enumerate(UPD_COLS):
        first, steps = None, None
        for stem, lab, col, ls, lw in lines:
            arm = upd_arm(sub, cell, sched, stem)
            if arm is None:
                continue
            t, hit, ret, debt, ev, r = arm
            first = first or ev
            if stem == "debt":
                evs = [e for e in r.get("events", []) if e.get("event") == "debt_budget"]
                if evs:
                    steps = (np.array([e["t"] for e in evs] + [t[-1]]), np.array([e["B"] for e in evs] + [evs[-1]["B"]]))
            axes[0, c].plot(t / 1000, hit, color=col, ls=ls, lw=lw)
            axes[1, c].plot(t / 1000, ret, color=col, ls=ls, lw=lw * 0.9)
            axes[2, c].plot(t / 1000, debt, color=col, ls=ls, lw=lw)
            rows += [[cell, sched, stem, int(a), round(float(b), 3), round(float(d), 4) if d == d else "", round(float(g), 3)]
                     for a, b, d, g in zip(t, hit, ret, debt)]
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
        axes[0, c].set_title(title, loc="left", fontweight="bold")
        axes[2, c].set_xlabel("query (thousands)")
        if c == 0:
            for k in range(3):
                axes[k, c].set_ylabel(rows_lab[k])
    hs = [Line2D([], [], color=col, ls=ls, lw=lw, label=lab) for _, lab, col, ls, lw in lines]
    hs = hs[:3] + [Line2D([], [], color="red", ls="--", lw=0.7, label="budget B (ReCal)")] + hs[3:] + [
        Line2D([], [], color="0.2", ls=":", lw=0.7, label="burst of updates")]
    legend_top(fig, hs, ncol=4)
    save(fig, out, "updates")
    write_csv(out, "updates", ["cell", "schedule", "arm", "query_index_end_of_batch", "hit_pct", "recall_of_hits", "debt"], rows)


SCALE_PANELS = [("Zipf 0.99, cache 1%", "0.99", "0.01"), ("Zipf 0.99, cache 10%", "0.99", "0.1"),
                ("Zipf 0.6, cache 1%", "0.6", "0.01"), ("Zipf 0.6, cache 10%", "0.6", "0.1")]


def fig_scaling(out):
    """hit rate at T = 0.9 against the number of vectors (SPACEV prefixes), cache a fixed share of the database"""
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.75))
    fig.subplots_adjust(left=0.065, right=0.995, top=0.8, bottom=0.2, wspace=0.24)
    rows = []
    hollow = False
    for c, (title, w, b) in enumerate(SCALE_PANELS):
        ax = axes[c]
        top = 1.0
        for tech, sk in (("ours", "recal"), ("aker", "aker"), ("prox", "prox")):
            lab, col, mk, lw = SYS[sk]
            pts = [(j, D.scale_point(tech, w, b, n, raw=True)) for j, n in enumerate(D.SCALE_NS)]
            pts = [(j, p) for j, p in pts if p]
            if not pts:
                continue
            ax.plot([j for j, _ in pts], [100 * p[0] for _, p in pts], color=col, lw=lw, zorder=3 if sk == "recal" else 2)
            for j, p in pts:
                hollow = hollow or not ok(sk, p[1])
                miss = sk != "recal" and D.unmet(p[1])
                ax.plot(j, 100 * p[0], marker=mk, ms=3.4, color=col, mfc=col if ok(sk, p[1]) else "white", mew=0.9, ls="none")
                if miss:
                    ax.plot(j, 100 * p[0], marker="x", ms=5.5, mec="black", mew=0.8, ls="none", zorder=5)
                top = max(top, 100 * p[0])
                rows.append([w, b, sk, D.SCALE_NS[j], round(100 * p[0], 3), round(p[1], 4), int(miss)])
        ax.set_ylim(0, top * 1.12)
        cat_x(ax, [f"{n // 1_000_000}M" for n in D.SCALE_NS])
        style_ax(ax, title)
        ax.set_xlabel("vectors in the database")
        if c == 0:
            ax.set_ylabel("hit rate (%)")
    legend_top(fig, [handle(k) for k in ("recal", "aker", "prox")] + [XHANDLE] + ([Line2D([], [], **HOLLOW)] if hollow else []))
    save(fig, out, "scaling")
    write_csv(out, "scaling", ["zipf", "budget", "system", "vectors", "hit_pct", "recall_of_hits", "no_setting_meets_target"], rows)


def fig_ablations(out):
    """ReCal ablations against the final preset: hit rate (bars) and recall of hits (dots) per cell"""
    arms = ["final"] + D.ABL_ARMS
    fig, axes = plt.subplots(2, 6, figsize=(FULL, 2.9), gridspec_kw={"height_ratios": [1.6, 1]}, sharex=True)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.9, bottom=0.3, wspace=0.42, hspace=0.1)
    rows = []
    for c, (title, cell, ds) in enumerate(D.PANELS):
        ax, st = axes[0, c], axes[1, c]
        res = {a: D.ablation_run(ds, cell, a) for a in arms}
        top = 1.0
        for j, a in enumerate(arms):
            r = res[a]
            if not r:
                continue
            col = SYS["recal"][1] if a == "final" else "#E8A06B"
            ax.bar(j, 100 * r["hit"], color=col, width=0.7)
            st.plot(j, r["ret"], marker="o", ms=2.8, color=SYS["recal"][1], mfc=SYS["recal"][1] if r["ret"] >= T else "white",
                    mew=0.8, ls="none")
            top = max(top, 100 * r["hit"])
            rows.append([cell, D.SWEEP_B[cell], a, round(100 * r["hit"], 3), round(r["ret"], 4)])
        ax.set_ylim(0, top * 1.12)
        st.axhline(T, color="black", lw=0.6)
        st.set_ylim(0.85, 1.0)
        st.set_yticks([0.9, 1.0])
        st.set_yticklabels([".9", "1"])
        ax.grid(alpha=0.3, axis="y")
        st.grid(alpha=0.3)
        ax.set_title(f"{SHORT[cell]}, {pct(D.SWEEP_B[cell])}", loc="left", fontweight="bold", fontsize=6.6)
        st.set_xticks(range(len(arms)))
        st.set_xticklabels([D.ABL_LABEL[a] for a in arms], rotation=90, ha="center", fontsize=5.6)
        if c == 0:
            ax.set_ylabel("hit rate (%)")
            st.set_ylabel("recall of hits")
    legend_top(fig, [Line2D([], [], color=SYS["recal"][1], lw=4, label="final preset"),
                     Line2D([], [], color="#E8A06B", lw=4, label="ablation"), Line2D([], [], **HOLLOW)])
    save(fig, out, "ablations")
    write_csv(out, "ablations", ["cell", "budget", "arm", "hit_pct", "recall_of_hits"], rows)


def fig_sensitivity(out):
    """hit rate at half and double of each constant against the final preset (dashed), and recall of hits"""
    consts = list(D.SENS)
    fig, axes = plt.subplots(2, 6, figsize=(FULL, 2.7), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.065, right=0.995, top=0.84, bottom=0.2, wspace=0.42, hspace=0.1)
    rows = []
    col = SYS["recal"][1]
    for c, (title, cell, ds) in enumerate(D.PANELS):
        ax, st = axes[0, c], axes[1, c]
        fin = D.headline_s0(cell, D.SWEEP_B[cell])
        ax.axhline(100 * fin["hit"], color="0.4", ls="--", lw=0.7)
        lo, hi = [100 * fin["hit"]], [100 * fin["hit"]]
        for j, k in enumerate(consts):
            for side, mk in (("half", "v"), ("double", "^")):
                r = D.sens_run(ds, cell, k, side)
                if not r:
                    continue
                ax.plot(j, 100 * r["hit"], marker=mk, ms=3.0, color=col, ls="none")
                st.plot(j, r["ret"], marker=mk, ms=2.6, color=col, mfc=col if r["ret"] >= T else "white", mew=0.7, ls="none")
                lo.append(100 * r["hit"])
                rows.append([cell, D.SWEEP_B[cell], k, side, round(100 * r["hit"], 3), round(r["ret"], 4)])
        pad = max(max(lo) - min(lo), 1.0) * 0.25
        ax.set_ylim(min(lo) - pad, max(lo) + pad)
        st.axhline(T, color="black", lw=0.6)
        st.axhline(fin["ret"], color="0.4", ls="--", lw=0.7)
        st.set_ylim(0.85, 1.0)
        st.set_yticks([0.9, 1.0])
        st.set_yticklabels([".9", "1"])
        ax.grid(alpha=0.3)
        st.grid(alpha=0.3)
        ax.set_title(f"{SHORT[cell]}, {pct(D.SWEEP_B[cell])}", loc="left", fontweight="bold", fontsize=6.6)
        st.set_xticks(range(len(consts)))
        st.set_xticklabels(consts, rotation=60, ha="right", fontsize=5.4)
        st.set_xlim(-0.5, len(consts) - 0.5)
        if c == 0:
            ax.set_ylabel("hit rate (%)")
            st.set_ylabel("recall of hits")
    hs = [Line2D([], [], color="0.4", ls="--", lw=0.7, label="final preset"),
          Line2D([], [], marker="v", ls="none", color=col, ms=3.0, label="half"),
          Line2D([], [], marker="^", ls="none", color=col, ms=3.0, label="double"), Line2D([], [], **HOLLOW)]
    legend_top(fig, hs, ncol=4)
    save(fig, out, "sensitivity")
    write_csv(out, "sensitivity", ["cell", "budget", "constant", "side", "hit_pct", "recall_of_hits"], rows)


def fig_drift_extra(out):
    """ReCal on a drifting stream with the debt rule, without it, and with the hold rule (p21)"""
    cols = [("SPACEV, one shift", "spacev-aker-0.6", "spacev"), ("TriviaQA, 3 shifts", "triviaqa-ip-0.6", "triviaqa"),
            ("LAION, 3 shifts", "rc-diffusiondb", "laion"), ("MedRAG, 3 shifts", "medrag-ip-100k", "medrag")]
    arms = [("none", "without budget B", "#7f7f7f", "-", 0.8), ("debt", "ReCal", SYS["recal"][1], "-", 1.2),
            ("hold", "hold rule", "#7A3E9D", "-", 0.9)]
    fig, axes = plt.subplots(2, 4, figsize=(FULL, 2.7), sharex="col")
    fig.subplots_adjust(left=0.075, right=0.995, top=0.85, bottom=0.12, wspace=0.26, hspace=0.14)
    import drift as R
    rows = []
    for c, (title, cell, ds) in enumerate(cols):
        starts = None
        for v, lab, col, ls, lw in arms:
            d = D.p21_run(ds, cell, v)
            if not d:
                continue
            starts = d.get("phase_starts")
            x = R.from_log(d["log"])
            axes[0, c].plot(x["t"] / 1000, 100 * x["hit"], color=col, ls=ls, lw=lw)
            axes[1, c].plot(x["t"] / 1000, x["ret"], color=col, ls=ls, lw=lw * 0.9)
            rows += [[cell, v, int(t), round(100 * h, 3), round(r, 4)] for t, h, r in zip(x["t"], x["hit"], x["ret"])]
        for k in range(2):
            for s0 in (starts or [])[1:]:
                axes[k, c].axvline(s0 / 1000, color="0.2", ls=":", lw=0.7)
            axes[k, c].grid(alpha=0.3)
        axes[1, c].axhline(T, color="red", lw=0.6, ls="--")
        axes[1, c].set_ylim(0.6, 1.01)
        axes[0, c].set_ylim(bottom=0)
        axes[0, c].set_title(title, loc="left", fontweight="bold")
        axes[1, c].set_xlabel("query (thousands)")
        if c == 0:
            axes[0, c].set_ylabel("hit rate (%)")
            axes[1, c].set_ylabel("recall of hits")
    hs = [Line2D([], [], color=col, ls=ls, lw=lw, label=lab) for _, lab, col, ls, lw in arms] + [
        Line2D([], [], color="0.2", ls=":", lw=0.7, label="workload shift")]
    legend_top(fig, hs, ncol=4)
    save(fig, out, "drift_extra")
    write_csv(out, "drift_extra", ["cell", "arm", "query_index_end_of_batch", "hit_pct", "recall_of_hits"], rows)


PHIS = (0.25, 0.5, 0.75)
RERUN_RING = dict(marker="D", ms=6, mfc="none", mec="black", mew=0.8, ls="none", zorder=6)
RERUN_HANDLE = Line2D([], [], label="not rerun", **{k: v for k, v in RERUN_RING.items() if k != "zorder"})
K_STATE_OVER = {("spacev-aker-0.99", 100)}
STATE_MARK = dict(marker="D", ms=5, mfc="none", mec="black", mew=0.8, ls="none", zorder=6)
STATE_HANDLE = Line2D([], [], label="ReCal's state exceeds the memory budget", **{k: v for k, v in STATE_MARK.items() if k != "zorder"})
NOT_RERUN_THR = ("spacev-aker-0.6", "spacev-aker-0.99")


U146 = f"{D.P}u146-recal-state-timed-spacev/spacev/"


def split_points(ds, cell, b):
    """{phi: (latency speedup, throughput speedup, source commit, (latency not rerun, throughput not rerun))};
    phi = 0 is node cache only, 1 is ReCal only. SPACEV ReCal parts come from the state-charged timed reruns (u146)
    where they exist. Latency: composed, misses charged DiskANN with the node cache of the remaining share.
    Throughput: replays."""
    rr = D.LAT13[cell][0]
    old_pre = f"{D.P}{rr[0]}/{rr[1]}/{cell}_b{b:g}"
    new_pre = f"{U146}{cell}_b{b:g}" if ds == "spacev" else None
    old = f"{D.P}p01e-latency/{ds}/{cell}_b{b:g}"
    L, Ld = D.alone_latency(ds, cell)
    full = {a: v[0] for a, v in D.replay_cell(cell, ds).items()}
    new_rep = {}
    if new_pre:
        new_rep = {x["arm"]: x["n"] / x["wall_s"] for x in D.jget(f"{U146}{cell}_replay_ours/replay.json") or []}
    base = new_rep.get("none") or full.get("none")
    out = {}
    node = D.node_latency(ds, cell, b)
    nq = new_rep.get(f"node@{b:g}") or full.get(f"node@{b:g}")
    out[0.0] = (L / node if node else None, nq / base if nq and base else None, "", (False, False))
    d = D.jget(f"{new_pre}_ours/ogreedy.json") if new_pre else None
    fresh = d is not None
    d = d or D.jget(f"{old_pre}_ours/ogreedy.json")
    if d:
        q = new_rep.get(f"ours@{b:g}") if fresh else full.get(f"ours@{b:g}")
        out[1.0] = (L / D._timing_stats(d, Ld)["mean"], q / base if q and base else None, d.get("git_commit", "")[:7],
                    (not fresh and ds == "spacev", not fresh and ds == "spacev"))
    for phi in PHIS:
        d = D.jget(f"{new_pre}_phi{phi:g}_ours/ogreedy.json") if new_pre else None
        fresh = d is not None
        d = d or D.jget(f"{old_pre}_phi{phi:g}_ours/ogreedy.json")
        dl = D.npget(f"{old_pre}_phi{phi:g}_node/backend_deep_lat.npy")
        if dl is None:
            dl = D.npget(f"{old}_phi{phi:g}_node/backend_deep_lat.npy")
        rep = D.jget(f"{old_pre}_phi{phi:g}_replay/replay.json") or []
        q = next((x["n"] / x["wall_s"] for x in rep if x["arm"].startswith("ours")), None)
        if d and dl is not None:
            out[phi] = (L / D._timing_stats(d, float(np.mean(dl)) * 1e3)["mean"], q / base if q and base else None,
                        d.get("git_commit", "")[:7], (not fresh and ds == "spacev", ds == "spacev"))
    return out


def fig_split(out):
    """speedup against the share phi of the 1% budget (MedRAG 0.1%) given to ReCal; the rest is DiskANN's node cache"""
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.4))
    fig.subplots_adjust(left=0.07, right=0.995, top=0.82, bottom=0.17, wspace=0.2)
    cols = ["#D55E00", "#E69F00", "#0072B2", "#56B4E9", "#009E73", "#CC79A7"]
    rows = []
    for i, (title, cell, ds) in enumerate(D.PANELS):
        b = D.SWEEP_B[cell]
        pts = split_points(ds, cell, b)
        for k, name in enumerate(("latency", "throughput")):
            xs = sorted(p for p, v in pts.items() if v[k] is not None and not np.isnan(v[k]))
            ys = [pts[p][k] for p in xs]
            axes[k].plot(xs, ys, color=cols[i], marker="o", ms=3, lw=1.0, label=title)
            if ys:
                j = int(np.argmax(ys))
                axes[k].plot(xs[j], ys[j], marker="*", ms=9, color=cols[i], mec="black", mew=0.5, ls="none", zorder=5)
            rows += [[cell, name, p, round(pts[p][k], 4), pts[p][2]] for p in xs]
    for k, name in enumerate(("latency speedup", "throughput speedup")):
        axes[k].axhline(1.0, color="0.45", ls="--", lw=0.8)
        axes[k].set_xlabel("share of the budget given to ReCal (0: node cache only, 1: ReCal only)")
        axes[k].set_xticks([0, 0.25, 0.5, 0.75, 1])
        axes[k].set_title(name, loc="left", fontweight="bold")
        axes[k].grid(alpha=0.3)
        axes[k].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    hs = [Line2D([], [], color=cols[i], marker="o", ms=3, lw=1.0, label=t) for i, (t, _, _) in enumerate(D.PANELS)] + [
        Line2D([], [], marker="*", ms=8, color="0.5", mec="black", mew=0.5, ls="none", label="best share"),
        Line2D([], [], color="0.45", ls="--", lw=0.8, label="DiskANN alone")]
    legend_top(fig, hs, ncol=4)
    save(fig, out, "split")
    write_csv(out, "split", ["cell", "metric", "phi", "speedup", "commit"], rows)


FIGS = {"hitrate": fig_hitrate, "latency": fig_latency, "throughput": fig_throughput, "tsweep": fig_tsweep,
        "varyk": fig_varyk, "lance": fig_lance, "backend_latency": fig_backend_latency,
        "drift": fig_drift, "updates": fig_updates,
        "scaling": fig_scaling, "ablations": fig_ablations, "sensitivity": fig_sensitivity,
        "drift_extra": fig_drift_extra, "split": fig_split}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--only", nargs="+", default=list(FIGS))
    a = ap.parse_args()
    for name in a.only:
        FIGS[name](Path(a.out))


if __name__ == "__main__":
    main()
