"""Main evaluation figure (rewrite proposal, 12-31): hit rate, latency speedup and throughput speedup in one figure.

One column per workload and three rows that share the memory-budget axis: (top) hit rate with ReCal's ratio to the best
baseline, (middle) latency speedup over DiskANN alone, (bottom) throughput speedup over DiskANN alone. It replaces the two
figures eval-hitrate (7.0 x 3.6 in) and eval-system (7.0 x 3.4 in) with one 7.0 x 3.8 in figure, from the same data and
with the same values (preview_a's hit_panel and f2_data). Unlike eval-system, throughput uses solid lines, since every
throughput point is measured (the dotted line is reserved for ReCal without the time of its cache path).

  python preview_main.py        -> out/eval-main.pdf
"""
from preview_common import *  # noqa: F403
import preview_a as A  # noqa: E402
import textcheck  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator  # noqa: E402

H_IN = 4.05  # 12-31: 3.8 in felt squeezed (Jialin); the one-row legend saves 0.15 in of the 4.2 in that fixed it


def log_ticks(ax, vals):
    lo, hi = min(vals) * 0.93, max(vals) * 1.12
    # 12-31: no 1.5x tick on the widest ranges (MedRAG), where its label touched the 2x label
    ticks = [t for t in ((1, 2, 3, 5, 10) if hi / lo > 10 else (1, 1.5, 2, 3, 5, 10)) if lo <= t <= hi]
    if len(ticks) < 2:
        ticks = sorted(set(ticks + [t for t in (0.8, 1.25) if lo <= t <= hi]))
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}\u00d7" for t in ticks]))   # 12-31: the same × as the ratio labels
    ax.yaxis.set_minor_locator(NullLocator())


def ratio_labels(ax, cell, ds):
    """ReCal's hit rate divided by the best baseline's ("3.4x"), at the smallest and largest memory budget, on one line along
    the top of the panel (12-31, Jialin: the staggered band of all four looked misaligned and lacked the x; four "3.4x" labels
    at 8 pt need 78 pt, a panel is 58 pt wide). The first label is left-aligned at the left frame and the last right-aligned
    at the right frame, so that each sits over its budget without crossing the frame."""
    bs = D.BUDGETS[cell]
    top = 0.0
    for b in bs:
        r = A.F.hit_ret(cell, ds, b)
        if "recal" in r:
            top = max(top, 100 * r["recal"][0])
    import matplotlib.transforms as mt
    out = []
    lo, hi = ax.get_ylim()
    ax.set_ylim(0, max(hi, top * 1.5))      # room for the labels and their arrows above ReCal's highest point
    tr = mt.blended_transform_factory(ax.transData, ax.transAxes)
    for j, x, ha in ((0, 0.03, "left"), (len(bs) - 1, 0.97, "right")):
        r = A.F.hit_ret(cell, ds, bs[j])
        bb = A.best_baseline(r)
        if bb is None or "recal" not in r:
            continue
        ratio = r["recal"][0] / bb[0] if bb[0] > 0 else float("inf")
        txt = ">50\u00d7" if ratio > 50 else (f"{ratio:.1f}\u00d7" if ratio < 10 else f"{ratio:.0f}\u00d7")
        out.append(ax.text(x, 0.965, txt, transform=ax.transAxes, ha=ha, va="top", fontsize=MIN_PT,
                           color=PS["recal"][1], zorder=7))
        # 12-31 (Jialin): a small, light arrow from the label down to the point it labels; it starts below the label's text
        # (shrinkA) and stops just above ReCal's marker (shrinkB)
        ax.annotate("", xy=(j, 100 * r["recal"][0]), xycoords="data", xytext=(j, 0.965), textcoords=tr,
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color=PS["recal"][1], alpha=0.55, mutation_scale=5,
                                    shrinkA=11, shrinkB=3.5), zorder=6)
    return out


def main():
    fig, axes = plt.subplots(3, 6, figsize=(FULL_IN, H_IN), gridspec_kw=dict(height_ratios=[1.25, 1, 1]))
    fig.subplots_adjust(left=0.07, right=0.995, top=0.88, bottom=0.11, wspace=0.5, hspace=0.16)
    hollow = False
    band = []
    for c, (title, cell, ds) in enumerate(ORDER):
        bs = D.BUDGETS[cell]
        axh, axl, axt = axes[0, c], axes[1, c], axes[2, c]
        hollow = A.hit_panel(axh, None, cell, ds, label_ratio=False, ms=3.4) or hollow
        # 12-31: color each cross like the baseline that has no setting meeting the target, so that the cross does not
        # read as belonging to the other baselines' markers drawn at the same spot (MedRAG at 0.03%)
        for j, b in enumerate(bs):
            hr = A.F.hit_ret(cell, ds, b)
            unmet = [sk for sk in ("aker", "prox", "qvcache") if f"{sk}_unmet_recall" in hr]
            if len(unmet) == 1:
                for ln in axh.lines:
                    if ln.get_marker() == "x" and list(ln.get_xdata()) == [j]:
                        ln.set_markeredgecolor(PS[unmet[0]][1])
        band += [(t, axh) for t in ratio_labels(axh, cell, ds)]
        axh.set_title(title, loc="left", fontweight="bold")
        lat, thr = A.f2_data(cell, ds)
        lv, tv = [], []
        for ax in (axl, axt):
            ax.axhline(1.0, color="0.45", ls="--", lw=0.8)
        for sk in SYSKEYS:
            lab, col, mk, ls, lw = PS[sk]
            pts = A.points(cell, bs, lat, sk)
            if pts:
                axl.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, ms=3.4, ls=ls, lw=lw * 0.9,
                         zorder=3 if sk == "recal" else 2)
                lv += [p[1] for p in pts]
            tp = A.points(cell, bs, thr, sk)
            if tp:
                axt.plot([p[0] for p in tp], [p[1] for p in tp], color=col, marker=mk, ms=3.4, ls=ls, lw=lw * 0.9,
                         zorder=3 if sk == "recal" else 2)
                tv += [p[1] for p in tp]
        for ax, src, vals in ((axl, lat, lv), (axt, thr, tv)):
            nodes = A.points(cell, bs, src, "node")
            ax.plot([p[0] for p in nodes], [p[1] for p in nodes], color=NODE[1], marker=NODE[2], ms=3.4, lw=NODE[4], zorder=2)
            vals += [p[1] for p in nodes]
        free = [(j, lat[b]["free"]) for j, b in enumerate(bs)]
        axl.plot([p[0] for p in free], [p[1] for p in free], color=PS["recal"][1], ls=":", lw=1.1)
        lv += [p[1] for p in free]
        # latency and throughput share one y range per workload, so that the two rows can be compared directly
        both = lv + tv
        for ax in (axl, axt):
            log_ticks(ax, both)
            ax.grid(alpha=0.3)
            # a point left out on purpose gets the cross of the hit-rate row, on the bottom axis line (outside the y range)
            for j, b in enumerate(bs):
                for sk in SYSKEYS:
                    if A.D.absent(cell, b, sk):
                        ax.plot(j, ax.get_ylim()[0], marker="x", ms=A.CROSS_MS, mec=PS[sk][1], mew=1.4, ls="none",
                                zorder=6, clip_on=False)
        for ax in (axh, axl, axt):
            figstyle.cat_x(ax, [f"{100 * b:g}" for b in bs])
            ax.set_xlim(-0.5, len(bs) - 0.5)    # 12-31: room at both ends, so that the band's labels stay inside the frame
        for ax in (axh, axl):
            ax.tick_params(labelbottom=False)
        axh.set_ylabel("")
    axes[0, 0].set_ylabel("hit rate (%)")
    axes[1, 0].set_ylabel("latency\nspeedup")
    axes[2, 0].set_ylabel("throughput\nspeedup")
    # 12-31: one legend row instead of two (Jialin asked for less vertical space). The dashed 1x line needs no entry (the rows
    # are speedups over DiskANN alone), and the cross's entry names the target by its symbol.
    hs = [h(k) for k in SYSKEYS] + [
        Line2D([], [], color=NODE[1], marker=NODE[2], lw=1.0, ms=3.4, label="node cache"),
        Line2D([], [], color=PS["recal"][1], ls=":", lw=1.1, label="ReCal, no cache-path time")]
    if hollow:
        hs.append(Line2D([], [], color="black", marker="x", ls="none", ms=5, label="no setting meets $T$"))
    with plt.rc_context({"legend.handlelength": 1.3, "legend.columnspacing": 0.55, "legend.handletextpad": 0.3}):
        fit(fig, hs, extras=lambda: figstyle.fig_xlabel(fig, XMEM, axes[2]))
    for leg in fig.legends:       # the row is wider than the panels, so center it on the page rather than over the panels
        bb = leg.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        leg.set_bbox_to_anchor((0.5, bb.y0), transform=fig.transFigure)
    ov, out = textcheck.overlaps(fig), textcheck.inside(fig, band)
    gap = textcheck.min_gaps(fig, band)
    print(f"CHECK eval-main: {len(ov)} overlapping text pairs {ov[:6]}; {len(out)} band labels crossing a frame {out[:6]}; "
          f"smallest gap between band labels {gap:.1f} pt; y tick labels clear the panel to their left by {textcheck.ytick_clearance(fig):.1f} pt")
    save_fixed(fig, "F-main", FULL_IN, H_IN)


if __name__ == "__main__":
    NAMEMAP["F-main"] = "eval-main"
    main()
    print("\n".join(A.PRINT))
