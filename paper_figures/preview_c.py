"""Previews F7 (ablation), F8 (recall target and K) and the three tables."""
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np

from preview_common import *  # noqa: F403
import paper_figs_ours_v2 as F  # noqa: E402

PRINT = []


def say(*a):
    PRINT.append(" ".join(str(x) for x in a))


ABL_WORK = [("LAION", "rc-diffusiondb", "laion"), ("TriviaQA 0.6", "triviaqa-ip-0.6", "triviaqa"),
            ("TriviaQA 0.99", "triviaqa-ip-0.99", "triviaqa"), ("MedRAG", "medrag-ip-100k", "medrag")]
WSTYLE = {"LAION": ("#E69F00", None), "TriviaQA 0.6": ("#009E73", None), "TriviaQA 0.99": ("#CC79A7", None),
          "MedRAG": ("#555555", None)}
VARIANTS = [("nodebt", "no debt limit"), ("ballk", "balls of size K only"), ("bestball", "serve from the best ball only"),
            ("nocal", "no recalibration"), ("nocalib", "no calibration"), ("noshell", "no shells"),
            ("sq4", "ReCal's own shell codes")]
REFS = [("oracle", "oracle"), ("exact", "exact backend")]
CONSTS = [("window", "half", "label window 10,000"), ("window", "double", "label window 40,000"),
          ("batch", "half", "batch 500"), ("batch", "double", "batch 2,000"),
          ("centers", "half", "centers probed 32"), ("centers", "double", "centers probed 128"),
          ("scoreballs", "half", "score balls 2"), ("scoreballs", "double", "score balls 6"),
          ("freeball", "half", "free-memory ball 10"), ("freeball", "double", "free-memory ball 40")]


def orig_head(cell):
    """seed-0 headline run at the original budget (state outside), the reference of the constants runs"""
    b = D.SWEEP_B[cell]
    if cell in (D.TQ06, D.TQ099):
        return D.headline_s0(cell, b)
    for r, i in D.HEAD13[cell]:
        d = D.jget(f"{D.P}{r}/{i}/{cell}_b{b:g}_s0/ogreedy.json")
        if d:
            s = D.log_stats(d["log"])
            return s
    return None


def run_stats(r):
    return dict(hit=r["hit"], ret=r["ret"]) if r else None


def draw_ablation(ax, allrows, version, full, ref):
    nb = len(ABL_WORK)
    h = 0.2
    y, ticks, labels, seps = 0.0, [], [], []
    for item in allrows:
        if item is None:
            y += 0.5
            seps.append(y - 0.75)
            continue
        key, name, kind = item
        for wi, (t, cell, ds) in enumerate(ABL_WORK):
            if kind == "c":
                c, side = key.split("/")
                r = run_stats(D.sens_run(ds, cell, c, side))
                base = full[t] if cell == D.MEDRAG else ref[t]
            else:
                r = run_stats(D.ablation_run(ds, cell, key))
                base = full[t]
            if not r or not base:
                continue
            share = 100 * r["hit"] / base["hit"]
            col, hatch = WSTYLE[t]
            ax.barh(y + (wi - (nb - 1) / 2) * h, share, height=h * 0.9, color=col, hatch=hatch, edgecolor="black", linewidth=0.3)
            if abs(r["ret"] - base["ret"]) > 0.01:
                ax.plot(share + 2.5, y + (wi - (nb - 1) / 2) * h, marker="o", ms=2.6, color="black", ls="none")
            say(f"F7{version} {name} {t}: hit {100 * r['hit']:.2f}% = {share:.1f}% of full ({100 * base['hit']:.2f}%), recall {r['ret']:.4f}"
                f" (full {base['ret']:.4f})")
        ticks.append(y)
        labels.append(name)
        y += 1.0
    ax.axvline(100, color="black", lw=0.8)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 150)
    ax.set_xlabel("hit rate, % of ReCal's (all parts)")
    ax.grid(alpha=0.3, axis="x")
    for s_ in seps:
        ax.axhline(s_, color="0.4", lw=0.7, ls="--")


def fig_f7(version):
    full = {t: run_stats(D.ablation_run(ds, cell, "final")) for t, cell, ds in ABL_WORK}
    ref = {t: orig_head(cell) for t, cell, ds in ABL_WORK}
    left = [(k, wrap(n), "v") for k, n in VARIANTS] + [None] + [(k, wrap(f"{n} (reference)"), "r") for k, n in REFS]
    hs = [matplotlib.patches.Patch(facecolor=WSTYLE[t][0], hatch=WSTYLE[t][1], edgecolor="black", linewidth=0.3, label=t) for t, _, _ in ABL_WORK]
    hs.append(Line2D([], [], color="black", lw=0.8, label="ReCal (all parts)"))
    hs.append(Line2D([], [], color="black", marker="o", ms=2.6, ls="none", label="recall differs >0.01"))
    if version == "a":
        fig, ax = plt.subplots(figsize=(COL_IN, 3.6))
        fig.subplots_adjust(left=0.4, right=0.98, top=0.7, bottom=0.12)
        draw_ablation(ax, left, version, full, ref)
        with plt.rc_context({"legend.handlelength": 1.0, "legend.columnspacing": 0.6, "legend.handletextpad": 0.3}):
            fit(fig, hs, ncol=3)
        save_fixed(fig, "F7a-ablation", COL_IN, 3.6)
        return
    fig, (ax, axc) = plt.subplots(1, 2, figsize=(FULL_IN, 3.2))
    fig.subplots_adjust(left=0.15, right=0.99, top=0.8, bottom=0.17, wspace=0.85)
    draw_ablation(ax, left, version, full, ref)
    draw_ablation(axc, [(f"{c}/{s}", n, "c") for c, s, n in CONSTS], version, full, ref)
    ax.set_title("variants", loc="left", fontweight="bold")
    axc.set_title("constants", loc="left", fontweight="bold")
    fit(fig, hs, ncol=6)
    save_fixed(fig, "F7b-ablation", FULL_IN, 3.2)


def wrap(name):
    import textwrap
    return "\n".join(textwrap.wrap(name, 20))


# ---------------- F8 ----------------
WCOL = {"SPACEV 0.6": "#D55E00", "SPACEV 0.99": "#0072B2", "TriviaQA 0.6": "#009E73", "TriviaQA 0.99": "#CC79A7", "LAION": "#E69F00",
        "MedRAG": "#333333"}
WMK = {"SPACEV 0.6": "o", "SPACEV 0.99": "D", "TriviaQA 0.6": "s", "TriviaQA 0.99": "^", "LAION": "v", "MedRAG": "P"}
KCELLS = [("SPACEV 0.99", "spacev-aker-0.99", "spacev"), ("TriviaQA 0.6", "triviaqa-ip-0.6", "triviaqa"), ("MedRAG", "medrag-ip-100k", "medrag")]


def sweep(kind, ds, cell, sk, xs):
    out = {}
    for x in xs:
        if kind == "k" and sk == "recal" and (cell, x) in F.K_STATE_OVER:
            continue
        p = F.sweep_point(kind, ds, cell, sk, x)
        if p:
            out[x] = p
    return out


def pick_t(ds, cell, sk, x):
    """(hit, recall, tuned T) of the baseline's best run with recall of hits >= x - TOL, over all its T runs; the run at x if none passes"""
    best = None
    for y in D.TS:
        p = F.sweep_point("t", ds, cell, sk, y)
        if p and p[1] >= x - TOL - 1e-9 and (best is None or p[0] > best[0]):
            best = (p[0], p[1], y)
    if best:
        return best
    own = F.sweep_point("t", ds, cell, sk, x)
    return (own[0], own[1], x) if own else None


def t_changes():
    for t, cell, ds in ORDER:
        for sk in ("aker", "prox", "qvcache"):
            for x in D.TS:
                own = F.sweep_point("t", ds, cell, sk, x)
                new = pick_t(ds, cell, sk, x)
                if not own or not new or abs(own[0] - new[0]) < 1e-9:
                    continue
                say(f"T SWEEP eval-tk-b {t} T {x:g} {PS[sk][0]}: {100 * own[0]:.2f}% (recall {own[1]:.3f}"
                    f"{', below target' if own[1] < x - TOL - 1e-9 else ''}) -> {100 * new[0]:.2f}% (recall {new[1]:.3f}, tuned for T {new[2]:g})")


def best_base(kind, ds, cell, xs):
    out = {}
    for x in xs:
        c = []
        pool = D.TS if kind == "t" else [x]
        for sk in ("aker", "prox", "qvcache"):
            for y in pool:
                p = F.sweep_point(kind, ds, cell, sk, y)
                if p and p[1] >= (x if kind == "t" else T) - TOL - 1e-9:
                    c.append((p[0], sk, p))
        if c:
            out[x] = max(c)
    return out


F8A_H = 3.0  # 1.8 in leaves no room for the 10-entry legend; see SIZE report


def fig_f8a():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_IN, F8A_H))
    fig.subplots_adjust(left=0.14, right=0.99, top=0.6, bottom=0.2, wspace=0.4)
    a1.plot([0.78, 0.97], [0.78, 0.97], color="black", lw=0.8)
    for t, cell, ds in ORDER:
        pts = sweep("t", ds, cell, "recal", D.TS)
        xs = sorted(pts)
        a1.plot(xs, [pts[x][1] for x in xs], color=WCOL[t], marker=WMK[t], ms=4, lw=1.1, ls="-")
        say(f"F8a recall vs T {t}: " + " ".join(f"T {x:g} -> {pts[x][1]:.4f} (hit {100 * pts[x][0]:.1f}%)" for x in xs))
    a1.set_xlabel("target T")
    a1.set_ylabel("achieved recall")
    a1.set_xticks(D.TS)
    a1.set_xticklabels([f"{x:g}".lstrip("0") if x in (0.8, 0.9) else "" for x in D.TS])
    a1.grid(alpha=0.3)
    for t, cell, ds in KCELLS:
        col, mk = WCOL[t], WMK[t]
        rp = sweep("k", ds, cell, "recal", D.KS)
        bb = best_base("k", ds, cell, D.KS)
        xs = [j for j, k in enumerate(D.KS) if k in rp]
        a2.plot(xs, [100 * rp[D.KS[j]][0] for j in xs], color=col, marker=mk, ms=4, lw=1.3, ls="-")
        xb = [j for j, k in enumerate(D.KS) if k in bb]
        a2.plot(xb, [100 * bb[D.KS[j]][0] for j in xb], color=col, marker=mk, mfc="white", ms=4, lw=1.1, ls="--")
        say(f"F8a hit vs K {t}: ReCal " + " ".join(f"K {k}: {100 * rp[k][0]:.1f}%" for k in D.KS if k in rp) + " | best baseline " +
            " ".join(f"K {k}: {100 * bb[k][0]:.1f}% ({bb[k][1]})" for k in D.KS if k in bb) +
            (" | K=100 ReCal: state exceeds the memory budget, marker only" if (cell, 100) in F.K_STATE_OVER else ""))
        for j, k in enumerate(D.KS):
            if (cell, k) in F.K_STATE_OVER:
                a2.plot(j, 0, marker="D", ms=6, mfc="none", mec="black", mew=1.2, ls="none", clip_on=False, zorder=8)
    a2.set_xticks(range(len(D.KS)))
    a2.set_xticklabels([str(k) for k in D.KS])
    a2.set_xlim(-0.3, len(D.KS) - 0.7)
    a2.set_ylim(0, None)
    a2.set_xlabel("K")
    a2.set_ylabel("hit rate (%)")
    a2.grid(alpha=0.3)
    hs = [Line2D([], [], color=WCOL[t], marker=WMK[t], lw=1.1, ms=4, label=t) for t, _, _ in ORDER]
    hs += [Line2D([], [], color="0.3", ls="-", lw=1.3, label="ReCal (K panel)"), Line2D([], [], color="0.3", ls="--", marker="o", mfc="white", ms=4, lw=1.1,
                                                                                         label="best baseline (K panel)"),
           Line2D([], [], color="black", lw=0.8, label="achieved = target"),
           Line2D([], [], marker="D", ms=6, mfc="none", mec="black", ls="none", label="ReCal's state exceeds the memory budget")]
    fit(fig, hs, ncol=3)
    save_fixed(fig, "F8a-recall-target-K", COL_IN, F8A_H)


CROSS_K = {("spacev-aker-0.99", "qvcache", 1), ("spacev-aker-0.99", "qvcache", 5)}
SEL_K100 = f"{D.P}p03b-aker-k100/medrag/medrag-ip-100k_b0.001_select_k100/aker_medrag-ip-100k_b0.001_T0.9_k100.json"


def k_point(ds, cell, sk, x):
    """(hit, recall of hits) of a K-sweep point; adds the runs the usual lookup skips (below target, or only the selection stage)"""
    if (cell, sk, x) in CROSS_K:
        return None
    if cell == "medrag-ip-100k" and sk in ("aker", "prox") and x == 100:
        r = D.jget(SEL_K100)[sk]
        return (r["hit"], r["ret"]) if r["ret"] >= T - TOL - 1e-9 else None
    p = F.sweep_point("k", ds, cell, sk, x)
    return p[:2] if p else None


def fig_f8b():
    fig = plt.figure(figsize=(FULL_IN, 3.0))
    gs = fig.add_gridspec(2, 6, hspace=1.05, wspace=0.5)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.8, bottom=0.12)
    blocks = []
    for c, (t, cell, ds) in enumerate(ORDER):
        blocks.append(("t", t, cell, ds, gs[0, c], D.TS))
    for c, (t, cell, ds) in enumerate(KCELLS):
        blocks.append(("k", t, cell, ds, gs[1, 2 * c:2 * c + 2], D.KS))
    used_x = False
    rows = {"t": [], "k": []}
    for kind, t, cell, ds, g1, xs_all in blocks:
        ax = fig.add_subplot(g1)
        rows[kind].append(ax)
        top = 1.0
        for sk in SYSKEYS:
            lab, col, mk, ls, lw = PS[sk]
            pts = {}
            for x in xs_all:
                if kind == "k" and sk == "recal" and (cell, x) in F.K_STATE_OVER:
                    continue
                if kind == "t" and sk != "recal":
                    q = pick_t(ds, cell, sk, x)
                    p = q[:2] if q else None
                elif kind == "k" and sk != "recal":
                    p = k_point(ds, cell, sk, x)
                else:
                    p = F.sweep_point(kind, ds, cell, sk, x)
                if p:
                    pts[x] = p
            xs = [j for j, x in enumerate(xs_all) if x in pts]
            if not xs:
                continue
            ax.plot(xs, [100 * pts[xs_all[j]][0] for j in xs], color=col, ls=ls, lw=lw * 0.9, zorder=3 if sk == "recal" else 2)
            for j in xs:
                p = pts[xs_all[j]]
                f = p[1] >= (xs_all[j] if kind == "t" and sk == "recal" else (xs_all[j] if kind == "t" else T) - (0 if sk == "recal" else TOL)) - 1e-9
                ax.plot(j, 100 * p[0], marker=mk, ms=4, color=col, ls="none", zorder=4)
                if kind == "k" and cell == "medrag-ip-100k" and xs_all[j] == 100 and sk in ("aker", "prox"):
                    say(f"TK plotted from the selection stage: {t} K 100 {lab} hit {100 * p[0]:.3f}% recall {p[1]:.3f}")
                if not f:
                    used_x = True
                    ax.plot(j, 0, marker="x", ms=7, mec=col, mew=1.4, ls="none", zorder=6, clip_on=False)
                    say(f"TK mark cross: {t} {kind} {xs_all[j]:g} {lab} (recall {p[1]:.3f}, hit {100 * p[0]:.2f}%)")
                top = max(top, 100 * p[0])
        for j, x in enumerate(xs_all):
            for sk in SYSKEYS:
                if kind == "k" and (cell, sk, x) in CROSS_K:
                    used_x = True
                    ax.plot(j, 0, marker="x", ms=7, mec=PS[sk][1], mew=1.4, ls="none", zorder=6, clip_on=False)
                    say(f"TK mark cross: {t} K {x} {PS[sk][0]} (no tested setting meets the target)")
            if kind == "k" and (cell, x) in F.K_STATE_OVER:
                ax.plot(j, 0, marker="D", ms=6, mfc="none", mec=PS["recal"][1], mew=1.2, ls="none", clip_on=False, zorder=6)
                say(f"TK mark diamond: {t} K {x} ReCal")
        ax.set_ylim(0, top * 1.12)
        ax.set_xticks(range(len(xs_all)))
        ax.set_xlim(-0.3, len(xs_all) - 0.7)
        ax.grid(alpha=0.3)
        ax.set_xticklabels([f"{x:g}".lstrip("0") if kind == "t" else f"{x:g}" for x in xs_all])
        ax.set_title(t, loc="left", fontweight="bold")
        if (kind == "t" and t == "SPACEV 0.6") or (kind == "k" and t == "SPACEV 0.99"):
            ax.set_ylabel("hit rate (%)")
    hs = [h(k) for k in SYSKEYS]
    if used_x:
        hs.append(Line2D([], [], color="0.4", marker="x", ls="none", ms=7, mew=1.4, label="no tested setting meets the target"))
    hs.append(Line2D([], [], marker="D", ms=6, mfc="none", mec="0.4", mew=1.2, ls="none", label="exceeds the memory budget"))

    def labels():
        figstyle.fig_xlabel(fig, "recall target T", rows["t"])
        figstyle.fig_xlabel(fig, "K (neighbors returned; T = 0.9)", rows["k"])

    fit(fig, hs, ncol=4, extras=labels)
    save_fixed(fig, "F8b-recall-target-K", FULL_IN, 3.0)


# ---------------- tables ----------------
PRIV = Path(__file__).resolve().parent / "tables"
PRIV.mkdir(exist_ok=True)
MD = []


def draw_table(name, title, header, rows, widths=None, width_in=None, note=None):
    """write the table as CSV and as a markdown block (collected in MD)"""
    import csv
    with open(PRIV / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    lines = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    if note:
        lines += ["", note]
    MD.append("\n".join(lines))
    (PRIV / f"{name}.md").write_text("\n".join(lines) + "\n")


def table_lance():
    reports = F.lance_by_cell()
    base = F.lance_baselines()
    rows = []
    for t, cell, ds in ORDER:
        bs = sorted(b for (c, b) in reports if c == cell)
        for b in bs:
            r = reports[(cell, b)]
            br = base.get((cell, b), {})
            cand = []
            for k in ("aker", "prox", "qvcache"):
                if f"{k}_hit" in br and float(br[f"{k}_recall_vs_lancedb"]) >= T - TOL - 1e-9:
                    n = r["normal_ms"]
                    cand.append((n / (float(br[f"{k}_cache_ms"]) + (1 - float(br[f"{k}_hit"])) * n), PS[k][0]))
            bb = max(cand) if cand else None
            rec = r["seeds"]["0"]["recall_of_hits"]
            rows.append([t if b == bs[0] else "", pct(b), f"{r['speedup_rule']:.3f}x", f"{bb[0]:.3f}x ({bb[1]})" if bb else "none meets the target",
                         f"{rec:.3f}"])
            say(f"T-a {t} {pct(b)}: ReCal {r['speedup_rule']:.3f}x, best baseline {bb}, recall {rec:.4f}")
    draw_table("table_lancedb", "ReCal speedup over LanceDB alone (one seed)",
               ["workload", "memory budget", "ReCal", "best baseline", "recall of hits"], rows, [1.3, 1.2, 0.9, 2.5, 1.0], width_in=FULL_IN,
               note="State counted: SPACEV 1%, MedRAG 0.1%. Other rows: state outside.")


def table_sens():
    header = ["constant (values tried)", ""] + [t for t, _, _ in ABL_WORK]
    rows = []
    groups = [("label window (10,000 / 40,000)", "window"), ("batch (500 / 2,000)", "batch"), ("centers probed (32 / 128)", "centers"),
              ("score balls (2 / 6)", "scoreballs"), ("free-memory ball (10 / 40)", "freeball")]
    ref = {c: D.headline_s0(c, D.SWEEP_B[c]) if c == D.MEDRAG else orig_head(c) for _, c, _ in ABL_WORK}
    rows.append(["reference run (seed 0)", "hit rate"] + [f"{100 * ref[c]['hit']:.2f}%" for _, c, _ in ABL_WORK])
    rows.append(["", "recall of hits"] + [f"{ref[c]['ret']:.3f}" for _, c, _ in ABL_WORK])
    for gname, const in groups:
        r1, r2 = [gname, "hit change"], ["", "recall of hits"]
        for t, cell, ds in ABL_WORK:
            vals = []
            for side in ("half", "double"):
                r = run_stats(D.sens_run(ds, cell, const, side))
                if r and ref[cell]:
                    vals.append((100 * (r["hit"] / ref[cell]["hit"] - 1), r["ret"]))
            if len(vals) == 2:
                dh = sorted(v[0] for v in vals)
                rc = sorted(v[1] for v in vals)
                r1.append(f"{dh[0]:+.1f}..{dh[1]:+.1f}%")
                r2.append(f"{rc[0]:.3f}-{rc[1]:.3f}".replace("0.", "."))
                say(f"T-b {gname} {t}: hit change {dh[0]:+.1f}..{dh[1]:+.1f}%, recall {rc[0]:.4f}..{rc[1]:.4f}")
            else:
                r1.append("pending")
                r2.append("pending")
        rows += [r1, r2]
    draw_table("table_sensitivity", "Constants varied one at a time (hit change against ReCal, recall of hits range)",
               header, rows, [1.9, 0.9] + [0.68] * 6, note="Hit change = variant run against the ReCal run of seed 0 with the same accounting: state counted for TriviaQA and MedRAG, original memory budget with state outside for LAION.")


def table_target():
    header = ["workload", ""] + [f"T = {t:g}" for t in D.TS]
    rows = []
    for t, cell, ds in ORDER:
        r1, r2 = [t, "ReCal hit / recall"], ["", "best baseline hit"]
        for x in D.TS:
            p = F.sweep_point("t", ds, cell, "recal", x)
            bb = best_base("t", ds, cell, [x]).get(x)
            r1.append(f"{100 * p[0]:.1f}% / {p[1]:.3f}".replace(" / 0.", " / .") if p else "pending")
            r2.append(f"{100 * bb[0]:.1f}%" if bb else "none meets")
            if p:
                say(f"T-c {t} T {x:g}: ReCal hit {100 * p[0]:.2f}% recall {p[1]:.4f}; best baseline {bb[1] if bb else None} "
                    f"{100 * bb[0] if bb else float('nan'):.2f}%")
        rows += [r1, r2]
    draw_table("table_recall_target", "Recall target (memory budget 1%; MedRAG 0.1%)", header, rows, [1.2, 1.5, 1.0, 1.0, 1.0, 1.0],
               note="Seed 0; state-counted ReCal runs wherever one exists.")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["f7a", "f7b", "f8a", "f8b", "ta", "tb", "tc"]
    if "f7a" in which:
        fig_f7("a")
    if "f7b" in which:
        fig_f7("b")
    if "f8a" in which:
        fig_f8a()
    if "f8b" in which:
        fig_f8b()
    if "ta" in which:
        table_lance()
    if "tb" in which:
        table_sens()
    if "tc" in which:
        table_target()
    if "tchg" in which:
        t_changes()
    print("\n".join(PRINT))
    print("\n\n".join(MD))
