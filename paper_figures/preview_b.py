"""Previews F3 (memory split), F4 (workload shift), F5 (data updates), F6 (database size)."""
import csv
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np

from preview_common import *  # noqa: F403
import paper_figs_ours_v2 as F  # noqa: E402
import drift_v2  # noqa: E402

PRINT = []
LAION_SPLIT = Path(__file__).resolve().parent / "data" / "laion_split.csv"


def say(*a):
    PRINT.append(" ".join(str(x) for x in a))


# ---------------- F3 ----------------
# state / (share x budget) of the split runs that did not charge state. The run files hold the state items only as aux counts of the
# last batch, so the ratio of those items to the budget is scaled to the logged state share of the full-share run
KNOWN_STATE = {"triviaqa-ip-0.6": 0.015, "triviaqa-ip-0.99": 0.009, "medrag-ip-100k": 0.031}


def _aux_ratio(key):
    d = D.jget(key)
    if not d:
        return None
    a = d["og_log"][-1]["aux"]
    return (a["cand_ids_vec"] + a["score_q"] + a["score_ids_vec"] + a["cal_vec"] + a["credit_vec"]) / a["budget_vec"]


def state_fraction(cell, phi):
    b = D.SWEEP_B[cell]
    r0 = D.HEAD13[cell][0]
    full = _aux_ratio(f"{D.P}{r0[0]}/{r0[1]}/{cell}_b{b:g}_s0/ogreedy.json")
    rr = D.LAT13[cell][0]
    x = _aux_ratio(f"{D.P}{rr[0]}/{rr[1]}/{cell}_b{b:g}_phi{phi:g}_ours/ogreedy.json")
    return None if x is None or full is None else x * KNOWN_STATE[cell] / full

SPLIT_STYLE = {"SPACEV 0.6": ("#D55E00", "o", "-"), "SPACEV 0.99": ("#0072B2", "D", "--"), "TriviaQA 0.6": ("#009E73", "s", "-."),
               "TriviaQA 0.99": ("#CC79A7", "^", ":"), "LAION": ("#E69F00", "v", "-"), "MedRAG": ("#000000", "P", "--")}


def laion_split_points(budget):
    rows = [r for r in csv.DictReader(open(LAION_SPLIT)) if float(r["budget"]) == budget]
    alone = next(float(r["node_ms"]) for r in rows if float(r["share"]) == 1.0)
    out = {}
    for r in rows:
        s = float(r["share"])
        if s == 0.0 and r["node_ms"]:
            out[s] = alone / float(r["node_ms"])
        elif r["recal_ms"]:
            out[s] = alone / float(r["recal_ms"])
    return out, alone


SPLIT_H = 3.3  # 2.4 in leaves 0.9 in for the panels; see SIZE report


def fig_f3():
    fig, (ax, axp) = plt.subplots(1, 2, figsize=(COL_IN, SPLIT_H), gridspec_kw={"width_ratios": [1.9, 1]})
    fig.subplots_adjust(left=0.14, right=0.99, top=0.55, bottom=0.17, wspace=0.3)
    state_marks, light = [], []
    for title, cell, ds in ORDER:
        col, mk, ls = SPLIT_STYLE[title]
        notcounted = set()
        if cell == "rc-diffusiondb":
            pts, alone = laion_split_points(0.01)
            say(f"F3 LAION 1% (u163, R=250, DiskANN alone {alone:.3f} ms): " + " ".join(f"phi {k:g} {v:.3f}" for k, v in sorted(pts.items())))
        else:
            sp = F.split_points(ds, cell, D.SWEEP_B[cell])
            pts = {}
            for phi, v in sp.items():
                if v[0] is None or np.isnan(v[0]):
                    continue
                if ds == "spacev" and v[3][0]:
                    state_marks.append((title, phi, v[0]))
                    continue
                pts[phi] = v[0]
                if ds != "spacev" and 0.0 < phi < 1.0:
                    fr = state_fraction(cell, phi)
                    say(f"F3 state / (share x budget) {title} phi {phi:g}: {100 * fr:.1f}%")
                    if fr > 0.05:
                        notcounted.add(phi)
            r = D.latency_cell(ds, cell, D.SWEEP_B[cell])
            pts[1.0] = r["alone"]["mean"] / r["recal"]["mean"]
            st = D.LAT_STATE.get((cell, D.SWEEP_B[cell]))
            if st and st[2] == "session":
                node = D.node_latency(ds, cell, D.SWEEP_B[cell])
                pts[0.0] = r["alone"]["mean"] / node
                say(f"F3 {title} share 0, one session {st[0]}/{st[1]}: DiskANN alone {r['alone']['mean']:.3f} ms, "
                    f"node cache {node:.3f} ms, ratio {pts[0.0]:.4f}x")
            say(f"F3 {title} {pct(D.SWEEP_B[cell])}: " + " ".join(f"phi {k:g} {v:.3f}" for k, v in sorted(pts.items())) +
                (f" | state exceeds the share at phi {[m[1] for m in state_marks if m[0] == title]}, marker only"
                 if any(m[0] == title for m in state_marks) else "") +
                (f" | state not counted at phi {sorted(notcounted)}" if notcounted else ""))
        xs = sorted(pts)
        ax.plot(xs, [pts[x] for x in xs], color=col, ls=ls, lw=1.2, alpha=1.0)
        for x in xs:
            if x in notcounted:
                ax.plot(x, pts[x], marker=mk, ms=5, mfc="white", mec=col, mew=1.0, ls="none", alpha=0.6, zorder=3)
                light.append((title, x))
            else:
                ax.plot(x, pts[x], marker=mk, ms=4, color=col, ls="none", zorder=4)
    for title, phi, _ in state_marks:
        ax.plot(phi, 1.0, marker="D", ms=5, mfc="none", mec="black", mew=0.9, ls="none", zorder=6, clip_on=False)
    ax.axhline(1.0, color="0.45", ls="--", lw=0.8)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
    ax.set_xlabel("share given to ReCal")
    ax.set_ylabel("latency speedup")
    ax.set_title("1% budget (MedRAG 0.1%)", loc="left", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    axp.set_title("LAION, 10%", loc="left", fontweight="bold")
    axp.set_xticks([0, 0.5, 1])
    axp.set_xticklabels(["0", ".5", "1"])
    axp.set_xlim(-0.1, 1.1)
    axp.set_xlabel("share given to ReCal")
    axp.grid(alpha=0.3)
    pts10, _ = laion_split_points(0.1)
    pend = [x for x in (0.0, 0.25, 0.5, 0.75, 1.0) if x not in pts10]
    if pts10:
        xs10 = sorted(pts10)
        axp.plot(xs10, [pts10[x] for x in xs10], color=SPLIT_STYLE["LAION"][0], marker="v", ms=4, lw=1.2)
        axp.axhline(1.0, color="0.45", ls="--", lw=0.8)
        axp.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    if pend:
        lo, hi = axp.get_ylim() if pts10 else (0.0, 1.0)
        yp = [(lo + hi) / 2] * len(pend)
        axp.plot(pend, yp, color="0.5", ls="--", lw=1.0, marker="o", ms=4, mfc="white", mec="0.5", mew=1.0)
    if not pts10:
        axp.set_yticks([])
    hs = [Line2D([], [], color=SPLIT_STYLE[t][0], marker=SPLIT_STYLE[t][1], ls=SPLIT_STYLE[t][2], lw=1.2, ms=4, label=t) for t, _, _ in ORDER]
    hs.append(Line2D([], [], color="0.45", ls="--", lw=0.8, label="DiskANN alone"))
    if state_marks:
        hs.append(Line2D([], [], marker="D", ms=5, mfc="none", mec="black", ls="none", label="state exceeds budget"))
    if light:
        hs.append(Line2D([], [], marker="o", ms=5, mfc="white", mec="0.5", ls="none", label="state not counted"))
    if pend:
        hs.append(Line2D([], [], color="0.5", ls="--", lw=1.0, marker="o", ms=4, mfc="white", mec="0.5", label="pending (data still running)"))
    with plt.rc_context({"legend.handlelength": 1.2, "legend.columnspacing": 0.7, "legend.handletextpad": 0.3}):
        fit(fig, hs, ncol=3)
    say("F3 lighter style (state not counted): " + ", ".join(f"{t} phi {x:g}" for t, x in light))
    save_fixed(fig, "F3-memory-split", COL_IN, SPLIT_H)


# ---------------- F4 ----------------
def windows(v, size=5000):
    out, cur = [], [0.0, 0.0, 0.0]
    for t, n, sv, rs in zip(v["t"], v["n"], v["sv"], v["rs"]):
        cur[0] += n
        cur[1] += sv
        cur[2] += rs
        if cur[0] >= size:
            out.append((t, 100 * cur[1] / cur[0], cur[2] / cur[1] if cur[1] else np.nan))
            cur = [0.0, 0.0, 0.0]
    return np.array(out)


def fig_f4():
    cells = [("SPACEV 0.6", "spacev-aker-0.6"), ("TriviaQA 0.6", "triviaqa-ip-0.6"), ("LAION", "rc-diffusiondb"),
             ("MedRAG", "medrag-ip-100k")]
    fig, axes = plt.subplots(2, 4, figsize=(FULL_IN, 2.8), sharex="col")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.75, bottom=0.14, wspace=0.35, hspace=0.12)
    lines = [("recal", "ReCal", "recal"), ("recal_none", "ReCal without the debt limit", None), ("aker", "Aker", "aker"),
             ("prox", "Proximity+", "prox"), ("qvcache", "QVCache", "qvcache")]
    lo = 1.0
    for c, (title, cell) in enumerate(cells):
        ser, starts, _, _ = drift_v2.series(cell)
        for key, lab, pk in lines:
            if key not in ser:
                continue
            w = windows(ser[key])
            if key == "recal_none":
                col, ls, lw, mk = "#7f7f7f", "-", 1.3, None
            else:
                _, col, mk, ls, lw = PS[pk]
            x = w[:, 0] / 1000
            axes[0, c].plot(x, w[:, 1], color=col, ls=ls, lw=lw * 0.9)
            axes[1, c].plot(x, w[:, 2], color=col, ls=ls, lw=lw * 0.9)
            lo = min(lo, np.nanmin(w[:, 2]))
            say(f"F4 {title} {lab}: windows {len(w)}, hit min/max {w[:, 1].min():.2f}/{w[:, 1].max():.2f}%, recall min {np.nanmin(w[:, 2]):.4f}")
        for r in range(2):
            for s in (starts[1:] if len(starts) > 1 else []):
                axes[r, c].axvline(s / 1000, color="0.3", ls=":", lw=0.8)
            axes[r, c].grid(alpha=0.3)
        target_line(axes[1, c])
        axes[0, c].set_title(title, loc="left", fontweight="bold")
        axes[1, c].set_xlabel("query (thousands)")
        axes[0, c].set_ylim(bottom=0)
    floor = np.floor(lo * 20) / 20
    for c in range(4):
        axes[1, c].set_ylim(floor, 1.0)
    axes[0, 0].set_ylabel("hit rate (%)")
    axes[1, 0].set_ylabel("recall of hits")
    hs = [h("recal", marker=False), Line2D([], [], color="#7f7f7f", lw=1.3, label="ReCal without the debt limit")] + [
        h(k, marker=False) for k in ("aker", "prox", "qvcache")] + [
        Line2D([], [], color="0.3", ls=":", lw=0.8, label="workload shift")]
    fit(fig, hs, ncol=4)
    save_fixed(fig, "F4-workload-shift", FULL_IN, 2.8)
    say(f"F4 recall axis floor {floor:.2f}; windows of 5,000 queries (16 per run)")


# ---------------- F5 ----------------
UPD = [("SPACEV", "spacev-aker-0.6", "spacev"), ("TriviaQA", "triviaqa-ip-0.6", "triviaqa-medrag")]
UPD_ARMS = [("debt", "ReCal", PS["recal"][1], "-", 1.4), ("frozen", "ReCal with the threshold frozen", "#6A3D9A", "-", 1.1),
            ("aker", "Aker", PS["aker"][1], "-", 1.1), ("prox", "Proximity+", PS["prox"][1], "--", 1.1)]


def upd_windows(sub, cell, sched, stem, size=5000):
    base = stem in ("aker", "prox")
    runs = [D.upd_base(sub, cell, sched, stem)] if base else [D.upd_recal(sub, cell, sched, stem, sd) for sd in F.UPD_SEEDS]
    if not all(runs):
        return None
    rkey = "served_retention_backend_sum" if base else "served_retention_sum"
    res = []
    for r in runs:
        v = dict(t=[b["t"] for b in r["log"]], n=[b["n"] for b in r["log"]], sv=[b["served"] for b in r["log"]],
                 rs=[b[rkey] for b in r["log"]])
        res.append(windows(v, size))
    k = min(len(x) for x in res)
    return np.mean([x[:k] for x in res], axis=0), r


def fig_f5():
    fig, axes = plt.subplots(2, 4, figsize=(FULL_IN, 2.8), sharex="col")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.72, bottom=0.14, wspace=0.35, hspace=0.12)
    used = set()
    lo, hi = 1.0, 0.0
    for k in range(4):
        wname, cell, sub = UPD[k // 2]
        sched = ("burst", "gradual")[k % 2]
        axh, axr = axes[0, k], axes[1, k]
        for stem, lab, col, ls, lw in UPD_ARMS:
            arm = upd_windows(sub, cell, sched, stem)
            if arm is None:
                say(f"F5 {wname} {sched} {lab}: no run")
                continue
            w, run = arm
            used.add(stem)
            z = 5 if stem == "debt" else 3
            axh.plot(w[:, 0] / 1000, w[:, 1], color=col, ls=ls, lw=lw, zorder=z)
            axr.plot(w[:, 0] / 1000, w[:, 2], color=col, ls=ls, lw=lw, zorder=z)
            lo, hi = min(lo, np.nanmin(w[:, 2])), max(hi, np.nanmax(w[:, 2]))
            say(f"F5 {wname} {sched} {lab}: {len(w)} windows, hit mean {np.nanmean(w[:, 1]):.2f}%, first {w[0, 1]:.2f}%, "
                f"last {w[-1, 1]:.2f}%, recall min {np.nanmin(w[:, 2]):.4f} max {np.nanmax(w[:, 2]):.4f}")
        r0 = D.upd_recal(sub, cell, sched, "debt", 0)
        first = None
        if r0:
            ev = [b["t"] for b in r0["log"] if b.get("events")]
            first = ev[0] if ev else None
        for ax in (axh, axr):
            ax.grid(alpha=0.3)
            if sched == "burst" and first:
                ax.axvline(first / 1000, color="0.3", ls=":", lw=0.8)
        target_line(axr)
        axh.set_ylim(bottom=0)
        axh.set_title(f"{wname}, {sched}", loc="left", fontweight="bold")
        axr.set_xlabel("query (thousands)")
    ylo, yhi = (0.78, 0.96) if lo >= 0.78 and hi <= 0.96 else (min(lo, 0.78), max(hi, 0.96))
    for ax in axes[1]:
        ax.set_ylim(ylo, yhi)
    say(f"F5 recall axis {ylo:.2f}-{yhi:.2f} (lowest window recall {lo:.4f}, highest {hi:.4f}); ReCal arms: mean of seeds {list(F.UPD_SEEDS)}, "
        "baselines: one run")
    axes[0, 0].set_ylabel("hit rate (%)")
    axes[1, 0].set_ylabel("recall of hits")
    hs = [Line2D([], [], color=c, ls=ls, lw=lw, label=lab) for stem, lab, c, ls, lw in UPD_ARMS if stem in used]
    hs.append(Line2D([], [], color="0.3", ls=":", lw=0.8, label="burst of updates"))
    fit(fig, hs, ncol=5)
    save_fixed(fig, "F5-data-updates", FULL_IN, 2.8)


# ---------------- robustness: F4 (a) and the recall row of F5 (b) ----------------
def fig_robust():
    cells = [("SPACEV 0.6", "spacev-aker-0.6"), ("TriviaQA 0.6", "triviaqa-ip-0.6"), ("LAION", "rc-diffusiondb"),
             ("MedRAG", "medrag-ip-100k")]
    fig = plt.figure(figsize=(FULL_IN, 4.0))
    gs = fig.add_gridspec(4, 4, height_ratios=[1.3, 1.0, 0.85, 1.0], hspace=0.14, wspace=0.35)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.8, bottom=0.1)
    ah = [fig.add_subplot(gs[0, c]) for c in range(4)]
    ar = [fig.add_subplot(gs[1, c], sharex=ah[c]) for c in range(4)]
    ab = [fig.add_subplot(gs[3, c]) for c in range(4)]
    lines = [("recal", "ReCal", "recal"), ("recal_none", "ReCal without the debt limit", None), ("aker", "Aker", "aker"),
             ("prox", "Proximity+", "prox"), ("qvcache", "QVCache", "qvcache")]
    lo = 1.0
    for c, (title, cell) in enumerate(cells):
        ser, starts, _, _ = drift_v2.series(cell)
        for key, lab, pk in lines:
            if key not in ser:
                continue
            w = windows(ser[key])
            if key == "recal_none":
                col, ls, lw = "#7f7f7f", "-", 1.3
            else:
                _, col, _, ls, lw = PS[pk]
            ah[c].plot(w[:, 0] / 1000, w[:, 1], color=col, ls=ls, lw=lw * 0.9)
            ar[c].plot(w[:, 0] / 1000, w[:, 2], color=col, ls=ls, lw=lw * 0.9)
            lo = min(lo, np.nanmin(w[:, 2]))
            say(f"ROBUST a {title} {lab}: {len(w)} windows, hit min/max {w[:, 1].min():.2f}/{w[:, 1].max():.2f}%, "
                f"recall min {np.nanmin(w[:, 2]):.4f}")
        for ax in (ah[c], ar[c]):
            for st in (starts[1:] if len(starts) > 1 else []):
                ax.axvline(st / 1000, color="0.3", ls=":", lw=0.8)
            ax.grid(alpha=0.3)
        ah[c].tick_params(labelbottom=False)
        target_line(ar[c])
        ah[c].set_title(title, loc="left", fontweight="bold")
        ar[c].set_xlabel("query (thousands)")
        ah[c].set_ylim(bottom=0)
    floor = np.floor(lo * 20) / 20
    for ax in ar:
        ax.set_ylim(floor, 1.0)
    ah[0].set_ylabel("hit rate (%)")
    ar[0].set_ylabel("recall of hits")
    ulo, uhi = 1.0, 0.0
    used = set()
    for k in range(4):
        wname, cell, sub = UPD[k // 2]
        sched = ("burst", "gradual")[k % 2]
        ax = ab[k]
        for stem, lab, col, ls, lw in UPD_ARMS:
            arm = upd_windows(sub, cell, sched, stem)
            if arm is None:
                continue
            w, _ = arm
            used.add(stem)
            ax.plot(w[:, 0] / 1000, w[:, 2], color=col, ls=ls, lw=1.6 if stem == "debt" else 1.1, zorder=5 if stem == "debt" else 3)
            ulo, uhi = min(ulo, np.nanmin(w[:, 2])), max(uhi, np.nanmax(w[:, 2]))
            say(f"ROBUST b {wname} {sched} {lab}: {len(w)} windows, recall min {np.nanmin(w[:, 2]):.4f} max {np.nanmax(w[:, 2]):.4f}")
        r0 = D.upd_recal(sub, cell, sched, "debt", 0)
        ev = [b["t"] for b in r0["log"] if b.get("events")] if r0 else []
        ax.grid(alpha=0.3)
        if sched == "burst" and ev:
            ax.axvline(ev[0] / 1000, color="0.3", ls=":", lw=0.8)
        target_line(ax)
        ax.set_title(f"{wname}, {sched}", loc="left", fontweight="bold")
        ax.set_xlabel("query (thousands)")
    ylo, yhi = (0.78, 0.96) if ulo >= 0.78 and uhi <= 0.96 else (min(ulo, 0.78), max(uhi, 0.96))
    for ax in ab:
        ax.set_ylim(ylo, yhi)
    ab[0].set_ylabel("recall of hits")
    say(f"ROBUST axes: (a) recall {floor:.2f}-1.00, (b) recall {ylo:.2f}-{yhi:.2f}; {sorted(used)} used")
    for ax, txt in ((ah[0], "(a) workload shifts"), (ab[0], "(b) data updates")):
        ax.annotate(txt, xy=(0, 1), xycoords="axes fraction", xytext=(-34, 15), textcoords="offset points", ha="left", va="bottom",
                    fontsize=LABEL_PT, fontweight="bold", annotation_clip=False)
    hs = [h("recal", marker=False), Line2D([], [], color="#7f7f7f", lw=1.3, label="ReCal without the debt limit"),
          Line2D([], [], color=UPD_ARMS[1][2], lw=1.1, label="ReCal with the threshold frozen")] + [
        h(k, marker=False) for k in ("aker", "prox", "qvcache")] + [
        Line2D([], [], color="0.3", ls=":", lw=0.8, label="workload shift (a), update burst (b)")]
    fit(fig, hs, ncol=4)
    save_fixed(fig, "F9-robustness", FULL_IN, 4.0)


# ---------------- F6 ----------------
def scale_data():
    out = {}
    for title, w, b in F.SCALE_PANELS:
        for tech, sk in (("ours", "recal"), ("aker", "aker"), ("prox", "prox")):
            pts = []
            for j, n in enumerate(D.SCALE_NS[1:]):
                p = D.scale_point(tech, w, b, n, raw=True)
                if p:
                    pts.append((j, p))
            out[(w, b, sk)] = pts
    return out


def fig_f6(version):
    data = scale_data()
    ns = D.SCALE_NS[1:]
    labels = [f"{n // 1_000_000}M" for n in ns]
    hollow = False
    if version == "a":
        fig, axes = plt.subplots(2, 2, figsize=(COL_IN, 3.0), sharex=True)
        fig.subplots_adjust(left=0.14, right=0.99, top=0.8, bottom=0.14, wspace=0.35, hspace=0.45)
        panels = [(("0.6", "0.01"), axes[0, 0]), (("0.6", "0.1"), axes[0, 1]), (("0.99", "0.01"), axes[1, 0]), (("0.99", "0.1"), axes[1, 1])]
        for (w, b), ax in panels:
            for sk in ("recal", "aker", "prox"):
                lab, col, mk, ls, lw = PS[sk]
                pts = data[(w, b, sk)]
                ax.plot([j for j, _ in pts], [100 * p[0] for _, p in pts], color=col, ls=ls, lw=lw, zorder=3 if sk == "recal" else 2)
                for j, p in pts:
                    okp = F.ok(sk, p[1])
                    hollow = hollow or not okp
                    ax.plot(j, 100 * p[0], marker=mk, ms=4, color=col, mfc=col if okp else "white", mew=1.0, ls="none")
                say(f"F6a SPACEV {w} {float(b) * 100:g}% {sk}: " + " ".join(f"{labels[j]} {100 * p[0]:.2f}%/{p[1]:.3f}" for j, p in pts))
            ax.set_title(f"SPACEV {w}, {float(b) * 100:g}%", loc="left", fontweight="bold")
            figstyle.cat_x(ax, labels)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.3)
        for ax in axes[1]:
            ax.set_xlabel("database size (vectors)")
        for ax in axes[:, 0]:
            ax.set_ylabel("hit rate (%)")
        hs = [h(k) for k in ("recal", "aker", "prox")]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(COL_IN, 1.8))
        fig.subplots_adjust(left=0.14, right=0.99, top=0.6, bottom=0.25, wspace=0.35)
        for ax, w in zip(axes, ("0.6", "0.99")):
            for sk in ("recal", "aker", "prox"):
                lab, col, mk, _, lw = PS[sk]
                for b, ls in (("0.01", "-"), ("0.1", "--")):
                    pts = data[(w, b, sk)]
                    ax.plot([j for j, _ in pts], [100 * p[0] for _, p in pts], color=col, ls=ls, lw=lw, marker=mk, ms=3.6,
                            zorder=3 if sk == "recal" else 2)
                    hollow = hollow or any(not F.ok(sk, p[1]) for _, p in pts)
            ax.set_title(f"SPACEV {w}", loc="left", fontweight="bold")
            figstyle.cat_x(ax, labels)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.3)
            ax.set_xlabel("database size (vectors)")
        axes[0].set_ylabel("hit rate (%)")
        hs = [h(k, marker=False) for k in ("recal", "aker", "prox")] + [
            Line2D([], [], color="0.3", ls="-", lw=1.1, label="1% memory budget"),
            Line2D([], [], color="0.3", ls="--", lw=1.1, label="10% memory budget")]
        say("F6b same values as F6a, two memory budgets as line styles")
    if hollow:
        hs.append(Line2D([], [], color="0.3", marker="o", ls="none", mfc="white", ms=4, label="recall of hits below the target"))
    fit(fig, hs, ncol=3)
    save_fixed(fig, "F6a-database-size" if version == "a" else "F6b-database-size", COL_IN, 3.0 if version == "a" else 1.8)


def drift_recall():
    """mean recall of hits and windows below 0.9 after the first shift, per workload and system"""
    from pathlib import Path
    import csv
    cells = [("SPACEV 0.6 (stages)", "spacev-aker-0.6"), ("TriviaQA 0.6", "triviaqa-ip-0.6"), ("LAION", "rc-diffusiondb"),
             ("MedRAG", "medrag-ip-100k")]
    names = [("recal", "ReCal"), ("recal_none", "ReCal without the debt limit"), ("aker", "Aker"), ("prox", "Proximity+"),
             ("qvcache", "QVCache")]
    rows = []
    for title, cell in cells:
        ser, starts, _, _ = drift_v2.series(cell)
        t0 = starts[1]
        for key, nm in names:
            v = ser.get(key)
            if v is None:
                rows.append([title, nm, "pending", "pending"])
                continue
            start = v["t"] - v["n"]
            m = start >= t0 - 1e-9
            mean = v["rs"][m].sum() / v["sv"][m].sum()
            w = []
            cur = [0.0, 0.0, 0.0, None]
            for ti, ni, sv, rs in zip(v["t"], v["n"], v["sv"], v["rs"]):
                if cur[3] is None:
                    cur[3] = ti - ni
                cur[0] += ni
                cur[1] += sv
                cur[2] += rs
                if cur[0] >= 5000:
                    w.append((cur[3], cur[2] / cur[1] if cur[1] else np.nan))
                    cur = [0.0, 0.0, 0.0, None]
            after = [r for st, r in w if st >= t0 - 1e-9 and not np.isnan(r)]
            below = sum(1 for r in after if r < 0.9)
            rows.append([title, nm, f"{mean:.3f}", f"{below} of {len(after)}"])
    header = ["workload", "system", "mean recall of hits after the shift", "windows below 0.9 after the shift"]
    note = ("Shift start = first workload shift in the stream: " + ", ".join(f"{t} at query {drift_v2.series(c)[1][1]}" for t, c in cells) +
            ". SPACEV in stages: the first of its three shifts (queries 24,994, 46,486, 67,980); everything after counts as after the shift, "
            "later stage changes included. Mean = sum of retention over all hits divided by the number of hits, over the logged batches "
            "that start at or after the shift (a batch holds 1,000 queries and none straddles a shift). Windows = consecutive groups of "
            "5,000 queries from the start of the logged series; only windows that start at or after the shift are counted, so the window "
            "containing the shift is excluded. Hit-less windows are dropped.")
    priv = Path(__file__).resolve().parent / "tables"
    priv.mkdir(exist_ok=True)
    with open(priv / "table_drift_recall.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    md = "### DRIFT RECALL\n\n| " + " | ".join(header) + " |\n|" + "---|" * 4 + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n\n" + note
    (priv / "table_drift_recall.md").write_text(md + "\n")
    return md


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["f3", "f4", "f5", "f6", "dr"]
    if "rb" in which:
        fig_robust()
    if "f3" in which:
        fig_f3()
    if "f4" in which:
        fig_f4()
    if "f5" in which:
        fig_f5()
    if "f6" in which:
        fig_f6("a")
        fig_f6("b")
    if "dr" in which:
        print(drift_recall())
    print("\n".join(PRINT))
