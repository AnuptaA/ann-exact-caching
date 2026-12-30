"""Previews F1 (hit rate), F2 (latency and throughput)."""
import matplotlib
import numpy as np

from preview_common import *  # noqa: F403
import paper_figs_ours_v2 as F  # noqa: E402

PRINT = []
CROSS = []
CROSS_MS = 6.5
# QVCache paper-rule untuned runs (p04-qvcache, original slot accounting, region table not charged): (hit %, recall)
QV_DEFAULT = {("spacev-aker-0.6", 0.01): (3.87, 0.682), ("spacev-aker-0.6", 0.1): (10.78, 0.785),
              ("spacev-aker-0.99", 0.01): (32.77, 0.846), ("spacev-aker-0.99", 0.1): (39.93, 0.960),
              ("rc-diffusiondb", 0.003): (59.37, 0.136), ("rc-diffusiondb", 0.01): (59.49, 0.291),
              ("rc-diffusiondb", 0.03): (58.90, 0.498), ("rc-diffusiondb", 0.1): (60.00, 0.741),
              ("medrag-ip-100k", 0.0003): (58.83, 0.271), ("medrag-ip-100k", 0.001): (65.22, 0.427),
              ("medrag-ip-100k", 0.003): (67.13, 0.627)}
AKER_DEFAULT_KEY = "runs/final/aker-tune-results/triviaqa2/aker_tune_diskann/{cell}/trace_b{b:g}_pre/init_at0.25_0.25.json"


def aker_default(cell, b):
    if not cell.startswith("triviaqa") or b not in (0.01, 0.1):
        return None
    d = D.jget(AKER_DEFAULT_KEY.format(cell=cell, b=b))
    if not d:
        return None
    lg = d["log"]
    sv = sum(e["served"] for e in lg)
    return 100 * sv / sum(e["n"] for e in lg), sum(e["served_retention_backend_sum"] for e in lg) / sv


# throughput (q/s) of the finished replays: 16 clients, ReCal state counted, audits as backend work
NEW_THR = {("medrag-ip-100k", 0.0003): dict(recal=144.915, aker=76.260, prox=76.252, node=76.407),
           ("rc-diffusiondb", 0.03): dict(recal=56.703, prox=37.445, aker=36.731, qvcache=33.289, node=30.227),
           ("rc-diffusiondb", 0.003): dict(recal=38.484, prox=30.195, aker=30.192, qvcache=29.114, node=29.180),
           ("spacev-aker-0.6", 0.03): dict(recal=104.694, prox=94.710, aker=94.310, node=93.195, qvcache=86.703),
           ("spacev-aker-0.6", 0.003): dict(recal=89.932, prox=90.369, aker=90.169, node=89.814, qvcache=84.946),
           ("triviaqa-ip-0.99", 0.03): dict(recal=38.572, prox=30.363, aker=29.969, qvcache=29.136, node=12.582),
           ("triviaqa-ip-0.6", 0.03): dict(recal=20.717, prox=15.477, aker=15.383, qvcache=13.904, node=12.574),
           ("triviaqa-ip-0.99", 0.003): dict(recal=25.869, aker=17.691, prox=17.624, qvcache=14.562, node=12.267),
           ("spacev-aker-0.99", 0.03): dict(recal=200.711, aker=166.418, prox=161.664, qvcache=140.836, node=107.995),
           ("spacev-aker-0.99", 0.003): dict(recal=154.745, prox=127.504, aker=126.000, qvcache=110.288, node=103.753)}
ALONE_QPS = {"medrag-ip-100k": 76.214, "rc-diffusiondb": 29.264, "spacev-aker-0.6": 89.459, "triviaqa-ip-0.99": 12.209, "triviaqa-ip-0.6": 12.203,
              "spacev-aker-0.99": 103.335}
PENDING_THR = {("triviaqa-ip-0.6", 0.003)}


def say(*a):
    PRINT.append(" ".join(str(x) for x in a))


def hit_panel(ax, st, cell, ds, label_ratio=True, ms=4, defaults=False):
    bs = D.BUDGETS[cell]
    data = {b: F.hit_ret(cell, ds, b) for b in bs}
    top, hollow = 1.0, False
    for sk in SYSKEYS:
        lab, col, mk, ls, lw = PS[sk]
        pts = [(j, data[b][sk]) for j, b in enumerate(bs) if sk in data[b]]
        if not pts:
            continue
        ax.plot([j for j, _ in pts], [100 * p[0] for _, p in pts], color=col, ls=ls, lw=lw, zorder=3 if sk == "recal" else 2)
        if st is not None:
            st.plot([j for j, _ in pts], [p[1] for _, p in pts], color=col, ls=ls, lw=0.7, alpha=0.7)
        for j, p in pts:
            f = F.ok(sk, p[1])
            hollow = hollow or not f
            ax.plot(j, 100 * p[0], marker=mk, ms=ms, mfc=col, mec=col, mew=1.0, ls="none", zorder=4)
            if st is not None:
                st.plot(j, p[1], marker=mk, ms=ms - 1, mfc=col, mec=col, mew=0.9, ls="none")
            if not f:
                ax.plot(j, 0, marker="x", ms=CROSS_MS, mec="black", mew=1.4, ls="none", zorder=6, clip_on=False)
                CROSS.append((ax, j))
                if st is not None:
                    st.plot(j, p[1], marker="x", ms=ms, mec="black", mew=0.7, ls="none", zorder=5)
            top = max(top, 100 * p[0])
    if defaults:
        for j, b in enumerate(bs):
            for sk, dv in (("qvcache", QV_DEFAULT.get((cell, b))), ("aker", aker_default(cell, b))):
                if dv is None:
                    continue
                col, mk = PS[sk][1], PS[sk][2]
                ax.plot(j, dv[0], marker=mk, ms=ms + 1, mfc="white", mec=col, mew=1.3, ls="none", zorder=5)
                st.plot(j, dv[1], marker=mk, ms=ms, mfc="white", mec=col, mew=1.2, ls="none", zorder=5)
                top = max(top, dv[0])
                say(f"F1b default {sk} {NAME[cell]} {pct(b)}: hit {dv[0]:.2f}% recall {dv[1]:.3f}")
    for j, b in enumerate(bs):
        r = data[b]
        bb = best_baseline(r)
        if bb is None or "recal" not in r:
            continue
        ratio = r["recal"][0] / bb[0] if bb[0] > 0 else float("inf")
        say(f"F1 {NAME[cell]} {pct(b)}: ReCal {100 * r['recal'][0]:.2f}% rec {r['recal'][1]:.4f}; best baseline {bb[1]} "
            f"{100 * bb[0]:.2f}%; ratio {ratio:.2f}")
        if label_ratio:
            txt = f"x{ratio:.1f}" if ratio < 10 else f"x{ratio:.0f}"
            if ratio > 50:
                txt = ">50x"
                say(f"F1 label '>50x': {NAME[cell]} {pct(b)} best baseline {100 * bb[0]:.2f}%, exact ratio {ratio:.1f}")
            ax.annotate(txt, (j, 100 * r["recal"][0]), textcoords="offset points", xytext=(0, 4), ha="center", va="bottom",
                        fontsize=MIN_PT, color=PS["recal"][1])
    ax.set_ylim(0, top * 1.22)
    figstyle.cat_x(ax, [pct(b) for b in bs])
    ax.grid(alpha=0.3)
    return hollow


def fig_f1(version):
    strips = version == "b"
    if strips:
        fig = plt.figure(figsize=(FULL_IN, 6.2))
        gs = fig.add_gridspec(5, 3, height_ratios=[2.2, 1.5, 0.75, 2.2, 1.5], hspace=0.12, wspace=0.27, left=0.07, right=0.995,
                              top=0.93, bottom=0.06)
    else:
        fig = plt.figure(figsize=(FULL_IN, 3.6))
        gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.3)
        fig.subplots_adjust(left=0.08, right=0.99, top=0.85, bottom=0.14)
    hollow = False
    for i, (title, cell, ds) in enumerate(ORDER):
        if strips:
            r0 = 0 if i < 3 else 3
            ax, st = fig.add_subplot(gs[r0, i % 3]), fig.add_subplot(gs[r0 + 1, i % 3])
        else:
            ax, st = fig.add_subplot(gs[i // 3, i % 3]), None
        hollow = hit_panel(ax, st, cell, ds) or hollow
        ax.set_title(title, loc="left", fontweight="bold")
        if i % 3 == 0:
            ax.set_ylabel("hit rate (%)")
        if strips:
            ax.tick_params(labelbottom=False)
            target_line(st)
            st.set_ylim(0.7, 1.0)
            st.set_yticks([0.7, 0.8, 0.9, 1.0])
            st.set_yticklabels([".7", ".8", ".9", "1"])
            figstyle.cat_x(st, [pct(b) for b in D.BUDGETS[cell]])
            st.grid(alpha=0.3)
            if i % 3 == 0:
                st.set_ylabel("recall of hits")
            if i >= 3:
                st.set_xlabel(XMEM)
        elif i >= 3:
            ax.set_xlabel(XMEM)
            ax.tick_params(axis="x", pad=4)
    hs = [h(k) for k in SYSKEYS]
    if hollow:
        hs.append(Line2D([], [], color="black", marker="x", ls="none", ms=5, label="no setting meets the target"))
    if strips:
        hs.append(Line2D([], [], color="black", lw=0.8, label="recall target 0.9"))
    fit(fig, [x for x in hs if x is not None])
    for ax, j in CROSS:
        x, y = ax.transData.transform((j, 0)) / fig.dpi
        say(f"F1 cross center from the left {x:.4f} in, from the bottom {y:.4f} in (page {FULL_IN} x 3.6)")
    save_fixed(fig, "F1a-hitrate" if version == "a" else "F1b-hitrate-recall", FULL_IN, 3.6)


# ---------------- F2 ----------------
def f2_data(cell, ds):
    bs = D.BUDGETS[cell]
    lat, thr = {}, {}
    rp = D.replay_cell(cell, ds)
    base = ALONE_QPS["spacev-aker-0.99"] if cell == "spacev-aker-0.99" else rp["none"][0]
    for b in bs:
        r = D.latency_cell(ds, cell, b)
        n = D.node_latency(ds, cell, b)
        A = r["alone"]["mean"]
        lat[b] = {k: A / v["mean"] for k, v in r.items() if isinstance(v, dict) and k != "alone"}
        if n:
            lat[b]["node"] = A / n
        lat[b]["free"] = 1.0 / (1.0 - r["recal"]["hit"])
        hr = F.hit_ret(cell, ds, b)
        t = {}
        for sk, arm in (("recal", "ours"), ("aker", "aker"), ("prox", "proximity"), ("qvcache", "qvcache"), ("node", "node")):
            if f"{arm}@{b:g}" in rp and (sk == "node" or f"{sk}_unmet_recall" not in hr):
                t[sk] = rp[f"{arm}@{b:g}"][0] / base
        if (cell, b) in PENDING_THR:
            t = {}
        if (cell, b) in NEW_THR:
            assert abs(base / ALONE_QPS[cell] - 1) < 0.001, (cell, base)
            for sk, q in NEW_THR[(cell, b)].items():
                if sk == "node" or f"{sk}_unmet_recall" not in hr:
                    t[sk] = q / base
                else:
                    say(f"F2 throughput {NAME[cell]} {pct(b)}: {PS[sk][0]} left out (no setting meets the target)")
        if t:
            thr[b] = t
    return lat, thr


def fig_f2():
    fig, axes = plt.subplots(2, 6, figsize=(FULL_IN, 3.4), sharey="col")
    fig.subplots_adjust(left=0.075, right=0.99, top=0.8, bottom=0.2, wspace=0.42, hspace=0.25)
    allv = []
    colv = []
    for c, (title, cell, ds) in enumerate(ORDER):
        bs = D.BUDGETS[cell]
        lat, thr = f2_data(cell, ds)
        v0 = len(allv)
        axl, axt = axes[0, c], axes[1, c]
        for ax in (axl, axt):
            ax.axhline(1.0, color="0.45", ls="--", lw=0.8)
        for sk in SYSKEYS:
            lab, col, mk, ls, lw = PS[sk]
            pts = [(j, lat[b][sk]) for j, b in enumerate(bs) if sk in lat[b]]
            if pts:
                axl.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, ms=3.4, ls=ls, lw=lw * 0.9,
                         zorder=3 if sk == "recal" else 2)
                allv += [p[1] for p in pts]
            tp = [(j, thr[b][sk]) for j, b in enumerate(bs) if b in thr and sk in thr[b]]
            if tp:
                axt.plot([p[0] for p in tp], [p[1] for p in tp], color=col, marker=mk, ms=4.5, ls=":", lw=0.7,
                         zorder=3 if sk == "recal" else 2)
                allv += [p[1] for p in tp]
        nodes = [(j, lat[b]["node"]) for j, b in enumerate(bs) if "node" in lat[b]]
        axl.plot([p[0] for p in nodes], [p[1] for p in nodes], color=NODE[1], marker=NODE[2], ms=3.4, lw=NODE[4], zorder=2)
        tn = [(j, thr[b]["node"]) for j, b in enumerate(bs) if b in thr and "node" in thr[b]]
        axt.plot([p[0] for p in tn], [p[1] for p in tn], color=NODE[1], marker=NODE[2], ms=4.5, ls=":", lw=0.7, zorder=2)
        allv += [p[1] for p in tn]
        free = [(j, lat[b]["free"]) for j, b in enumerate(bs)]
        axl.plot([p[0] for p in free], [p[1] for p in free], color=PS["recal"][1], ls=":", lw=1.1)
        allv += [p[1] for p in free]
        for b in bs:
            say(f"F2 {title} {pct(b)} latency: " + " ".join(f"{k} {v:.3f}" for k, v in lat[b].items() if k != "free") +
                (" | throughput: " + " ".join(f"{k} {v:.3f}" for k, v in thr[b].items()) if b in thr else " | throughput: not measured"))
        axl.set_title(title, loc="left", fontweight="bold")
        colv.append(allv[v0:])
        for ax in (axl, axt):
            figstyle.cat_x(ax, [f"{100 * b:g}" for b in bs])
            ax.grid(alpha=0.3)
        axl.tick_params(labelbottom=False)
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
    has_pending = False
    for c in range(6):
        lo, hi = min(colv[c]) * 0.93, max(colv[c]) * 1.12
        ticks = [t for t in (1, 1.5, 2, 3, 5, 10) if lo <= t <= hi]
        if len(ticks) < 2:
            ticks = sorted(set(ticks + [t for t in (0.8, 1.25) if lo <= t <= hi]))
        pend = [j for j, b in enumerate(D.BUDGETS[ORDER[c][1]]) if (ORDER[c][1], b) in PENDING_THR]
        if pend:
            has_pending = True
            ym = (lo * hi) ** 0.5
            axes[1, c].plot(pend, [ym] * len(pend), color="0.5", ls="--" if all(b - a == 1 for a, b in zip(pend, pend[1:])) else "none", lw=1.0,
                            marker="o", ms=4.5, mfc="white", mec="0.5", mew=1.0, zorder=3)
        axes[0, c].set_yscale("log")
        axes[0, c].set_ylim(lo, hi)
        axes[0, c].yaxis.set_major_locator(FixedLocator(ticks))
        axes[0, c].yaxis.set_major_formatter(FixedFormatter([f"{t:g}x" for t in ticks]))
        axes[0, c].yaxis.set_minor_locator(NullLocator())
        axes[1, c].tick_params(labelleft=True)
        axes[0, c].tick_params(labelleft=True)
        say(f"F2 {ORDER[c][0]} y range {lo:.2f}-{hi:.2f}, ticks {ticks}")
    axes[0, 0].set_ylabel("latency speedup")
    axes[1, 0].set_ylabel("throughput speedup")
    for c in range(6):
        axes[1, c].set_xlabel("")
    hs = [Line2D([], [], color="0.45", ls="--", lw=0.8, label="DiskANN alone")] + [h(k) for k in SYSKEYS] + [
        Line2D([], [], color=NODE[1], marker=NODE[2], lw=1.0, ms=3.4, label=NODE[0]),
        Line2D([], [], color=PS["recal"][1], ls=":", lw=1.1, label="ReCal, without cache-path time")]
    if has_pending:
        hs.append(Line2D([], [], color="0.5", ls="--", lw=1.0, marker="o", ms=4.5, mfc="white", mec="0.5", label="pending (data still running)"))
    fit(fig, hs, ncol=4, extras=lambda: figstyle.fig_xlabel(fig, XMEM, axes[1]))
    save_fixed(fig, "F2-latency-throughput", FULL_IN, 3.4)
    return allv


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["f1a", "f2"]
    if "f1a" in which:
        fig_f1("a")
    if "f1b" in which:
        fig_f1("b")
    if "f2" in which:
        v = fig_f2()
        say("F2 value range", round(min(v), 3), round(max(v), 3))
    print("\n".join(PRINT))
