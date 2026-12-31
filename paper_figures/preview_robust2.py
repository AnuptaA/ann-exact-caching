"""Robustness figure (rewrite proposal, 12-31): preview_b's fig_robust with the variant renamed and a shorter page.

The variant without the debt technique (debt_budget=0, debt_auto=False: no rising target, no pauses) was labeled
"ReCal without the debt limit"; no shift run reached the debt limit, so the label now says what is switched off:
"ReCal without debt tracking". The page is 3.5 in tall instead of 4.0 in; the data and values are unchanged.

  python preview_robust2.py      -> out/eval-robustness2.pdf
"""
from preview_common import *  # noqa: F403
from preview_b import windows, upd_windows, UPD, UPD_ARMS, say, PRINT  # noqa: F401
import drift_v2  # noqa: E402
import textcheck  # noqa: E402

H_IN = 3.15  # 12-31: 3.3 in with a two-row legend; one row saves 0.15 in


def fig_robust2():
    cells = [("SPACEV 0.6", "spacev-aker-0.6"), ("TriviaQA 0.6", "triviaqa-ip-0.6"), ("LAION", "rc-diffusiondb"),
             ("MedRAG", "medrag-ip-100k")]
    fig = plt.figure(figsize=(FULL_IN, H_IN))
    # 12-31: a taller spacer row, so that the label "(b) data updates" clears the tick labels of (a)
    gs = fig.add_gridspec(4, 4, height_ratios=[1.1, 0.9, 0.9, 0.95], hspace=0.12, wspace=0.35)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.8, bottom=0.1)
    ah = [fig.add_subplot(gs[0, c]) for c in range(4)]
    ar = [fig.add_subplot(gs[1, c], sharex=ah[c]) for c in range(4)]
    ab = [fig.add_subplot(gs[3, c]) for c in range(4)]
    lines = [("recal", "ReCal", "recal"), ("recal_none", "ReCal without debt tracking", None), ("aker", "Aker", "aker"),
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
        ah[c].set_ylim(bottom=0)
    floor = np.floor(lo * 20) / 20
    for ax in ar:
        ax.set_ylim(floor, 1.0)
        ax.set_yticks([t for t in (0.8, 0.9) if t >= floor])   # no 1.0 label, which touched the hit rate's 0 label
    ah[0].set_ylabel("hit rate\n(%)")
    ar[0].set_ylabel("recall\nof hits")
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
        # 12-31: the workload names that the text uses (SPACEV 0.6, TriviaQA 0.6)
        ax.set_title(f"{wname} 0.6, {sched}", loc="left", fontweight="bold")
        ax.set_xlabel("query (thousands)")
    ylo, yhi = (0.78, 0.96) if ulo >= 0.78 and uhi <= 0.96 else (min(ulo, 0.78), max(uhi, 0.96))
    for ax in ab:
        ax.set_ylim(ylo, yhi)
    ab[0].set_ylabel("recall\nof hits")
    say(f"ROBUST axes: (a) recall {floor:.2f}-1.00, (b) recall {ylo:.2f}-{yhi:.2f}; {sorted(used)} used")
    for ax, txt in ((ah[0], "(a) workload shifts"), (ab[0], "(b) data updates")):
        ax.annotate(txt, xy=(0, 1), xycoords="axes fraction", xytext=(-34, 15), textcoords="offset points", ha="left", va="bottom",
                    fontsize=LABEL_PT, fontweight="bold", annotation_clip=False)
    # 12-31: one legend row instead of two (Jialin asked for less vertical space); the variant labels follow the ablation
    # table's "no debt tracking" and the text's "frozen threshold"
    hs = [h("recal", marker=False), Line2D([], [], color="#7f7f7f", lw=1.3, label="ReCal, no debt tracking"),
          Line2D([], [], color=UPD_ARMS[1][2], lw=1.1, label="ReCal, frozen threshold")] + [
        h(k, marker=False) for k in ("aker", "prox", "qvcache")] + [
        Line2D([], [], color="0.3", ls=":", lw=0.8, label="shift / burst")]
    with plt.rc_context({"legend.handlelength": 1.3, "legend.columnspacing": 0.55, "legend.handletextpad": 0.3}):
        fit(fig, hs)
    for leg in fig.legends:       # center the row on the page
        bb = leg.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        leg.set_bbox_to_anchor((0.5, bb.y0), transform=fig.transFigure)
    ov = textcheck.overlaps(fig, tol=0.0)
    print(f"CHECK eval-robustness2: {len(ov)} overlapping text pairs {ov[:8]}")
    save_fixed(fig, "F9-robustness2", FULL_IN, H_IN)




if __name__ == "__main__":
    NAMEMAP["F9-robustness2"] = "eval-robustness2"
    fig_robust2()
    print("\n".join(PRINT))
