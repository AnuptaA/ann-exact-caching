#!/usr/bin/env python3
"""Figure 1 (concept): the same data, the same two past queries and the same new query q* under three caches.

  (a) one entry per past query, a distance threshold per entry (Aker-like): q* is outside both thresholds -> miss
  (b) result cache, hits from the union of entries (QVCache-like): q* is answered from the cached result vectors,
      which hold only some of its K nearest vectors -> hit with partial recall, no guarantee
  (c) ReCal: entries are expanded balls (top-k' > k of each past query), hits from the union -> all K nearest vectors
      of q* are cached; the hit is accepted because the recall model predicts it is high

Schematic 2-D example (k = 5, k' = 20); the recall numbers in the panels are computed on the drawn points.

v3 (12-31): same scene as v2, drawn shorter and in the style of Figs. 2 and 5: each panel is cropped to the region
around the queries (not square), the outcome is in the panel title, panels are separated by thin gray lines instead
of frames, balls have a solid outline, fonts are 8 pt at 7.0 in (the paper's text width), and the legend is one row.

  python3 concept_diagram_v3.py OUT.pdf [OUT.png]
"""
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

K, KP = 5, 20
BLUE, ORANGE, GREEN, GRAY = "#0072B2", "#D55E00", "#009E73", "#B8B8B8"
BALL_FC = (0.0, 0.62, 0.451, 0.16)   # as in Figs. 2 and 5
FS, LW, WIDTH = 8, 0.8, 7.0


def scene(seed):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-1, 1, size=(5, 2)) * 1.6
    X = np.vstack([c + rng.normal(scale=0.55, size=(160, 2)) for c in centers])
    return X, rng


def knn(X, q, k):
    return np.argsort(((X - q) ** 2).sum(1))[:k]


def build(seed):
    X, rng = scene(seed)
    i1, i2 = rng.choice(len(X), 2, replace=False)
    q1, q2 = X[i1] + rng.normal(scale=0.05, size=2), X[i2] + rng.normal(scale=0.05, size=2)
    d12 = np.linalg.norm(q1 - q2)
    if not 0.9 < d12 < 1.5:
        return None
    mid = (q1 + q2) / 2
    perp = np.array([-(q2 - q1)[1], (q2 - q1)[0]]) / d12
    qs = mid + perp * rng.choice([-1, 1]) * rng.uniform(0.15, 0.45)
    res1, res2 = knn(X, q1, K), knn(X, q2, K)
    big1, big2 = knn(X, q1, KP), knn(X, q2, KP)
    true = knn(X, qs, K)
    union = np.unique(np.r_[res1, res2])
    ball = np.unique(np.r_[big1, big2])
    # (a) per-entry thresholds: half of the distance from the query to its k-th neighbor
    t1 = 0.8 * np.linalg.norm(X[res1[-1]] - q1)
    t2 = 0.8 * np.linalg.norm(X[res2[-1]] - q2)
    miss_a = np.linalg.norm(qs - q1) > 1.5 * t1 and np.linalg.norm(qs - q2) > 1.5 * t2
    # (b) answer = k nearest cached vectors of the union of result sets
    ans_b = union[np.argsort(((X[union] - qs) ** 2).sum(1))[:K]]
    rec_b = len(set(ans_b) & set(true)) / K
    rec_c = len(set(true) & set(ball)) / K
    r1, r2 = np.linalg.norm(X[big1[-1]] - q1), np.linalg.norm(X[big2[-1]] - q2)
    # balls of similar size that fit the panel; q* clearly apart from both queries
    ok = (miss_a and 0.4 <= rec_b <= 0.6 and rec_c == 1.0 and len(set(res1) & set(res2)) <= 1
          and max(r1, r2) < 1.8 * min(r1, r2) and max(r1, r2) < 0.9
          and min(np.linalg.norm(qs - q1), np.linalg.norm(qs - q2)) > 0.22)
    # keep the picture readable: q* is not on top of a cached vector, balls overlap a little but are not nested
    return dict(X=X, q1=q1, q2=q2, qs=qs, res1=res1, res2=res2, big1=big1, big2=big2, true=true, union=union,
                ball=ball, t1=t1, t2=t2, ans_b=ans_b, rec_b=rec_b, rec_c=rec_c, ok=ok)


def find():
    for seed in range(60000):
        s = build(seed)
        if s and s["ok"]:
            s["seed"] = seed
            return s
    raise SystemExit("no scene")


def draw_base(ax, s, title):
    X = s["X"]
    ax.scatter(X[:, 0], X[:, 1], s=5, c=GRAY, linewidths=0, zorder=1)
    ax.set_title(title, fontsize=FS, pad=2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def main():
    s = find()
    # rotate the scene (distances, and so every neighbor set and recall, stay the same) so that q1 and q2 sit side
    # by side: the region around the queries is then wider than tall, which keeps the figure short
    th = np.arctan2(*(s["q2"] - s["q1"])[::-1])
    rot = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    s["X"] = s["X"] @ rot.T
    for k in ("q1", "q2", "qs"):
        s[k] = rot @ s[k]
    X, q1, q2, qs = s["X"], s["q1"], s["q2"], s["qs"]
    r1, r2 = (np.linalg.norm(X[s["big1"][-1]] - q1), np.linalg.norm(X[s["big2"][-1]] - q2))
    ext = np.vstack([q1 - r1, q1 + r1, q2 - r2, q2 + r2, qs - 0.35, qs + 0.2])
    lo, hi = ext.min(0) - 0.08, ext.max(0) + 0.08
    asp = (hi[1] - lo[1]) / (hi[0] - lo[0])
    L, RGT, TOP, LEG, GAP = 0.01, 0.99, 0.17, 0.20, 0.04       # inches: title band, legend band; GAP between panels
    pw = (WIDTH * (RGT - L) - 2 * GAP) / 3
    ph = pw * asp
    height = TOP + ph + LEG
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, height))
    fig.subplots_adjust(left=L, right=RGT, top=1 - TOP / height, bottom=LEG / height, wspace=GAP * 3 / (3 * pw))
    print(f"panel {pw:.2f} x {ph:.2f} in, figure {WIDTH} x {height:.2f} in")
    for ax in axs:
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])

    def mark_queries(ax):
        ax.scatter(*q1, marker="*", s=70, c=BLUE, edgecolors="k", linewidths=0.4, zorder=6)
        ax.scatter(*q2, marker="*", s=70, c=BLUE, edgecolors="k", linewidths=0.4, zorder=6)
        ax.scatter(*qs, marker="*", s=95, c=ORANGE, edgecolors="k", linewidths=0.5, zorder=7)
        ax.text(q1[0], q1[1] + 0.13, r"$q_1$", fontsize=7, ha="center", color=BLUE, zorder=8)
        ax.text(q2[0], q2[1] + 0.13, r"$q_2$", fontsize=7, ha="center", color=BLUE, zorder=8)
        away = qs - X[s["true"]].mean(0)
        away = away / max(np.linalg.norm(away), 1e-9)
        ax.text(*(qs + away * 0.2), r"$q^*$", fontsize=8, ha="center", va="center", color=ORANGE, zorder=8)
        ax.scatter(X[s["true"], 0], X[s["true"], 1], s=34, facecolors="none", edgecolors=ORANGE, linewidths=0.9,
                   zorder=5)

    # (a) one entry per past query, a threshold per entry
    ax = axs[0]
    draw_base(ax, s, "(a) Per-entry thresholds: miss")
    for q, t, r in ((q1, s["t1"], s["res1"]), (q2, s["t2"], s["res2"])):
        ax.add_patch(Circle(q, t, fill=False, ls="--", lw=LW, ec=BLUE, zorder=3))
        ax.scatter(X[r, 0], X[r, 1], s=11, c=BLUE, linewidths=0, zorder=4)
    mark_queries(ax)

    # (b) result cache, hits from the union of entries
    ax = axs[1]
    draw_base(ax, s, f"(b) Union of result sets: recall {s['rec_b']:.1f}")
    ax.scatter(X[s["union"], 0], X[s["union"], 1], s=11, c=BLUE, linewidths=0, zorder=4)
    for j in s["ans_b"]:
        ax.plot([qs[0], X[j, 0]], [qs[1], X[j, 1]], lw=0.5, c=BLUE, alpha=0.55, zorder=2)
    mark_queries(ax)

    # (c) ReCal: expanded balls
    ax = axs[2]
    draw_base(ax, s, f"(c) ReCal, larger regions: recall {s['rec_c']:.1f}")
    for q, b in ((q1, s["big1"]), (q2, s["big2"])):
        r = np.linalg.norm(X[b[-1]] - q)
        ax.add_patch(Circle(q, r, fc=BALL_FC, ec=GREEN, lw=LW, zorder=2))
    ax.scatter(X[s["ball"], 0], X[s["ball"], 1], s=11, c=GREEN, linewidths=0, zorder=4)
    for j in s["true"]:
        ax.plot([qs[0], X[j, 0]], [qs[1], X[j, 1]], lw=0.5, c=GREEN, alpha=0.7, zorder=2)
    mark_queries(ax)

    handles = [Line2D([], [], marker="*", ls="", c=BLUE, mec="k", mew=0.4, ms=7, label="past query"),
               Line2D([], [], marker="*", ls="", c=ORANGE, mec="k", mew=0.4, ms=8, label=r"new query $q^*$"),
               Line2D([], [], marker="o", ls="", mfc="none", mec=ORANGE, ms=5.5, label=rf"{K} nearest vectors of $q^*$"),
               Line2D([], [], marker="o", ls="", c=BLUE, ms=3.5, label="cached (past result)"),
               Line2D([], [], marker="o", ls="", c=GREEN, ms=3.5, label="cached (larger region)"),
               Line2D([], [], marker="o", ls="", c=GRAY, ms=3, label="other")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=FS, frameon=False, handletextpad=0.2,
               columnspacing=1.1, borderaxespad=0.0, bbox_to_anchor=(0.5, 0.0), handlelength=1.0)
    # thin gray lines between the panels, as in Fig. 5
    for a, b in zip(axs[:-1], axs[1:]):
        x = (a.get_position().x1 + b.get_position().x0) / 2
        fig.add_artist(Line2D([x, x], [LEG / height + 0.02, 1 - 0.02], transform=fig.transFigure, c="#999999", lw=0.6))
    fig.savefig(sys.argv[1])
    if len(sys.argv) > 2:
        fig.savefig(sys.argv[2], dpi=220)
    print(f"seed {s['seed']}: recall (b) {s['rec_b']:.2f}, (c) {s['rec_c']:.2f}")


if __name__ == "__main__":
    main()
