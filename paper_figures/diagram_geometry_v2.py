"""Feature-geometry diagram (Deciding Hits), one column wide.

  python3 diagram_geometry_v2.py OUT.pdf [OUT.png]
"""
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

W, H = 3.33, 1.7
LEG_DY = 0.17  # extra height below the drawing for the legend's second row
FS = 8
BLUE, ORANGE, GREEN, GRAY = "#0072B2", "#D55E00", "#009E73", "#B8B8B8"
LW = 0.8
BALL_FC = (0.0, 0.62, 0.451, 0.16)
R = 0.36
RING = 1.3 * R
DOT_S, SQ_S, GRAY_S = 7, 8, 5
CY = 0.90
DIVIDERS = [1.05, 2.105]
BOUNDS = [(0.03, 1.03), (1.07, 2.09), (2.125, 3.31)]
CLAB = "#A0447F"
CLAB_FS = 6.5
K = 3  # a served query's result is its K nearest cached vectors
GAP = 0.045  # all shell samples and cached vectors but the K-th stay this far from the dashed circle
RES_S, RES_EC, RES_LW = 9, "k", 0.5  # result vectors: larger dots with a thin dark ring

plt.rcParams.update({
    "font.size": FS, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans", "axes.linewidth": LW})


def pol(c, r, deg):
    a = np.deg2rad(deg)
    return np.array([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
    return np.linalg.norm(p - (a + t * ab))


class Scene:
    """Records everything drawn so labels can be checked against it."""

    def __init__(self):
        self.circles = []
        self.segments = []
        self.points = []
        self.problems = []

    def circle(self, c, r):
        self.circles.append((np.array(c, float), r))

    def segment(self, a, b):
        self.segments.append((np.array(a, float), np.array(b, float)))

    def point(self, p, rad):
        self.points.append((np.array(p, float), rad))


class Panel:
    def __init__(self, scene, bounds, cy):
        self.scene = scene
        self.bounds = bounds
        self.cy = cy
        self.keepout = []
        self.placed = []

    def ok(self, p, margin):
        for c, r in self.scene.circles:
            if abs(np.linalg.norm(p - c) - r) < margin:
                return False
        for a, b in self.scene.segments:
            if seg_dist(p, a, b) < margin:
                return False
        for q, rad in self.keepout:
            if np.linalg.norm(p - q) < rad:
                return False
        return True

    def place(self, n, accept, rng, dmin, margin=0.045, tries=40000):
        x0, x1 = self.bounds
        out = []
        for _ in range(tries):
            if len(out) == n:
                break
            p = np.array([rng.uniform(x0 + 0.02, x1 - 0.02), self.cy + rng.uniform(-0.5, 0.5)])
            if not accept(p) or not self.ok(p, margin):
                continue
            if any(np.linalg.norm(p - s) < dmin for s in out + self.placed):
                continue
            out.append(p)
        if len(out) < n:
            raise RuntimeError(f"placed {len(out)} of {n}")
        self.placed += out
        return np.array(out)


def build(seed=0):
    fig = plt.figure(figsize=(W, H + LEG_DY))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(-LEG_DY, H)
    ax.set_aspect("equal")
    ax.axis("off")
    rng = np.random.default_rng(seed)
    sc = Scene()
    sym_labels = []
    texts = []

    def label(p, s, color="k", sym=False, fs=FS):
        t = ax.text(p[0], p[1], s, fontsize=fs, zorder=10, ha="center", va="center", color=color)
        texts.append(t)
        if sym:
            sym_labels.append(t)
        return t

    def keep(panel, p, rad):
        panel.keepout.append((np.array(p, float), rad))

    def draw(pts, marker, s, color, rad, z=5, ec="face", lw=0):
        for p in pts:
            sc.point(p, rad)
        ax.scatter(*np.array(pts).T, s=s, c=color, marker=marker, linewidths=lw, edgecolors=ec, zorder=z)

    def ball(c, ring=True):
        ax.add_patch(Circle(c, R, fc=BALL_FC, ec=GREEN, lw=LW, zorder=2))
        sc.circle(c, R)
        if ring:
            ax.add_patch(Circle(c, RING, fc="none", ec=BLUE, lw=LW, ls=(0, (1.5, 2)), zorder=2))
            sc.circle(c, RING)

    def plus(c):
        ax.scatter(*c, marker="+", s=22, c=GREEN, linewidths=LW, zorder=6)
        sc.point(c, 0.035)

    def query(q, rq):
        ax.add_patch(Circle(q, rq, fc="none", ec=ORANGE, lw=LW, ls=(0, (3, 2)), zorder=6))
        sc.circle(q, rq)
        ax.scatter(*q, marker="*", s=34, c=ORANGE, edgecolors="k", linewidths=0.3, zorder=8)
        sc.point(q, 0.045)

    def ringed(p):
        ax.scatter(*p, marker="o", s=34, facecolors="none", edgecolors=ORANGE, linewidths=LW, zorder=9)
        sc.point(p, 0.06)

    def pull(pan, dots, q, rq, targets):
        """Move, for each target in turn, the dot nearest to it among those outside the dashed
        circle onto the target, so that the result lies where the panel needs it."""
        dots = np.array(dots, float)
        for t in targets:
            i = min((j for j in range(len(dots)) if np.linalg.norm(dots[j] - q) > rq + 1e-9),
                    key=lambda j: np.linalg.norm(dots[j] - t))
            pan.placed = [np.array(t, float) if np.array_equal(p, dots[i]) else p for p in pan.placed]
            dots[i] = t
        return dots

    def draw_cached(dots, q, rq):
        """Draw the cached vectors, with a ring around the result (the K nearest to q). Check that
        r_q is the distance from q to the K-th of them and that every other cached vector lies
        clearly inside or outside the dashed circle."""
        d = np.linalg.norm(dots - q, axis=1)
        o = np.argsort(d)
        draw(dots[o[K:]], "o", DOT_S, GREEN, 0.03)
        draw(dots[o[:K]], "o", RES_S, GREEN, 0.03, 7.5, RES_EC, RES_LW)
        if abs(d[o[K - 1]] - rq) > 1e-9 or d[o[K - 2]] > rq - GAP or d[o[K]] < rq + GAP:
            sc.problems.append(("result", tuple(d[o[:K + 1]].round(3))))

    def check_missing(q, rq, squares, circled):
        """Check that the circled shell samples (the missing vectors) lie clearly inside the dashed
        circle and every other shell sample clearly outside it."""
        for s in squares:
            d = np.linalg.norm(np.array(s) - q)
            if any(np.allclose(s, m) for m in circled) != (d < rq) or abs(d - rq) < GAP:
                sc.problems.append(("shell sample", tuple(np.round(s, 2))))

    def grays(panel, n, centers, qs):
        def acc(p):
            if any(np.linalg.norm(p - c) < RING + 0.04 for c in centers):
                return False
            return all(np.linalg.norm(p - q) > rq + 0.05 for q, rq in qs)
        for dmin in (0.14, 0.12, 0.10):
            try:
                return panel.place(n, acc, rng, dmin, margin=0.0)
            except RuntimeError:
                continue
        raise RuntimeError("gray dots")

    centers_x = [0.54, 1.56, 2.72]
    titles = ["(a) Inside a ball", "(b) Near the edge", "(c) Between balls"]
    unders = ["fit $\\leq$ 1", "fit $>$ 1", "union of two balls"]
    for x, t, u in zip(centers_x, titles, unders):
        label((x, H - 0.09), t)
        label((x, 0.33), u)
    for xd in DIVIDERS:
        ax.plot([xd, xd], [0.27, H - 0.03], c="#999999", lw=0.6, zorder=0)

    # ---------------- (a)
    c = np.array([0.54, CY])
    pan = Panel(sc, BOUNDS[0], CY)
    q = c + [0.08, 0.10]
    rq = 0.16
    ball(c)
    query(q, rq)
    plus(c)
    r_end = pol(c, R, 245)
    ax.plot(*zip(c, r_end), c=GREEN, lw=LW, zorder=6)
    sc.segment(c, r_end)
    rq_end = pol(q, rq, -30)
    ax.plot(*zip(q, rq_end), c=ORANGE, lw=LW, zorder=7)
    sc.segment(q, rq_end)
    for p_, s_, col, rad in [
            (pol(c, 0.2, 245) + [-0.065, 0.0], "$r$", GREEN, 0.09),
            (c + [0.27, -0.075], "$r_q$", ORANGE, 0.11)]:
        label(p_, s_, color=col, sym=True, fs=CLAB_FS)
        keep(pan, p_, rad)
    p_ = c + [-0.14, 0.0]
    label(p_, "$c$", color=GREEN, sym=True, fs=CLAB_FS)
    keep(pan, p_, 0.09)
    keep(pan, c, 0.05)
    keep(pan, q, 0.06)
    dots = pan.place(12, lambda p: np.linalg.norm(p - c) < R, rng, 0.095)
    dots = pull(pan, dots, q, rq, [rq_end])  # the 3rd-nearest cached vector onto the end of the r_q line
    draw_cached(dots, q, rq)
    sq = [pol(c, 1.15 * R, a) for a in (25, 85, 145, 205, 320)]
    draw(sq, "s", SQ_S, BLUE, 0.03)
    check_missing(q, rq, sq, [])
    pan.placed += sq
    draw(grays(pan, 8, [c], [(q, rq)]), "o", GRAY_S, GRAY, 0.025, 1)

    # ---------------- (b)
    c = np.array([1.56, CY])
    pan = Panel(sc, BOUNDS[1], CY)
    q = c + [0.35, 0.0]
    rq = 0.17
    ball(c)
    query(q, rq)
    plus(c)
    p_ = c + [-0.085, 0.0]
    label(p_, "$c$", color=GREEN, sym=True, fs=CLAB_FS)
    keep(pan, p_, 0.09)
    keep(pan, c, 0.05)
    keep(pan, q, 0.06)
    intruder = c + [0.41, 0.06]
    dots = pan.place(12, lambda p: np.linalg.norm(p - c) < R, rng, 0.095)
    # two cached vectors into the neighborhood, the 3rd-nearest onto its edge
    dots = pull(pan, dots, q, rq, [pol(q, 0.12, 215), pol(q, rq, 128)])
    draw_cached(dots, q, rq)
    others = [pol(c, 1.15 * R, a) for a in (45, 105, 160, 225, 290)]
    draw([intruder] + others, "s", SQ_S, BLUE, 0.03)
    ringed(intruder)
    check_missing(q, rq, [intruder] + others, [intruder])
    pan.placed += [intruder] + others
    draw(grays(pan, 8, [c], [(q, rq)]), "o", GRAY_S, GRAY, 0.025, 1)

    # ---------------- (c)
    cl, cr = np.array([2.495, CY]), np.array([2.845, CY])
    pan = Panel(sc, BOUNDS[2], CY)
    q = (cl + cr) / 2 + [0.0, 0.26]
    rq = 0.16
    ball(cl, ring=False)
    ball(cr)
    query(q, rq)
    plus(cl)
    plus(cr)
    for cc, off, s_ in [(cl, -0.185, "$c_1$"), (cr, 0.1, "$c_2$")]:
        p_ = cc + [off, 0.0]
        label(p_, s_, color=GREEN, sym=True, fs=CLAB_FS)
        keep(pan, p_, 0.1)
        keep(pan, cc, 0.05)
    keep(pan, q, 0.06)
    intruder = np.array([q[0] + 0.03, q[1] + 0.095])
    own_l = pan.place(9, lambda p: np.linalg.norm(p - cl) < R and np.linalg.norm(p - cr) >= R, rng, 0.095)
    lens = pan.place(4, lambda p: np.linalg.norm(p - cl) < R and np.linalg.norm(p - cr) < R, rng, 0.095)
    own_r = pan.place(9, lambda p: np.linalg.norm(p - cr) < R and np.linalg.norm(p - cl) >= R, rng, 0.095)
    dots = np.vstack([own_l[:7], lens, own_r[:7]])
    # three cached vectors into the neighborhood, the 3rd-nearest onto its edge
    dots = pull(pan, dots, q, rq, [pol(q, 0.11, 240), pol(q, 0.11, 295), pol(q, rq, 190)])
    draw_cached(dots, q, rq)
    others = [pol(cr, 1.15 * R, a) for a in (-20, -65, -110, 25, 70)]
    draw([intruder] + others, "s", SQ_S, BLUE, 0.03)
    ringed(intruder)
    check_missing(q, rq, [intruder] + others, [intruder])
    pan.placed += [intruder] + others
    draw(grays(pan, 8, [cr, cl], [(q, rq)]), "o", GRAY_S, GRAY, 0.025, 1)

    # ---------------- legend, two centered rows (one row is wider than the column)
    items = [
        (Line2D([], [], marker="*", ls="", c=ORANGE, mec="k", mew=0.3, ms=6.5), "query $q$"),
        (Line2D([], [], marker="o", ls="", c=GREEN, ms=3.3), "cached"),
        (Line2D([], [], marker="o", ls="", c=GREEN, mec=RES_EC, mew=RES_LW,
                ms=3.3 * (RES_S / DOT_S) ** 0.5), "result"),
        (Line2D([], [], marker="s", ls="", c=BLUE, ms=3.3), "shell sample"),
        (Line2D([], [], marker="o", ls="", mfc="none", mec=ORANGE, ms=5), "missing vector"),
        (Line2D([], [], marker="o", ls="", c=GRAY, ms=3), "other")]
    legs = []
    for row, y in ((items[:3], LEG_DY / (H + LEG_DY)), (items[3:], 0.0)):
        legs.append(fig.legend(handles=[h for h, _ in row], labels=[s for _, s in row],
                               loc="lower center", ncol=len(row), fontsize=FS, frameon=False,
                               handletextpad=0.2, columnspacing=0.7, borderaxespad=0.0,
                               bbox_to_anchor=(0.5, y), handlelength=1.0))
    return fig, ax, texts, sym_labels, legs, sc


def rect_circle_hit(x0, y0, x1, y1, c, r, pad):
    nx, ny = np.clip(c[0], x0, x1), np.clip(c[1], y0, y1)
    dmin = np.hypot(c[0] - nx, c[1] - ny)
    dmax = max(np.hypot(c[0] - x, c[1] - y) for x in (x0, x1) for y in (y0, y1))
    return dmin - pad <= r <= dmax + pad


def check(fig, ax, texts, sym_labels, legs, sc):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()

    def ext(t):
        b = t.get_window_extent(rend)
        (x0, y0), (x1, y1) = inv.transform([(b.x0, b.y0), (b.x1, b.y1)])
        return x0, y0, x1, y1

    boxes = [ext(t) for t in texts]
    bad = list(sc.problems)
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                bad.append((texts[i].get_text(), texts[j].get_text()))
    for t in sym_labels:
        x0, y0, x1, y1 = ext(t)
        pad = 0.012
        for c, r in sc.circles:
            if rect_circle_hit(x0, y0, x1, y1, c, r, pad):
                bad.append((t.get_text(), f"circle r={r:.2f}"))
        for a, b in sc.segments:
            for s in np.linspace(0, 1, 40):
                p = a + s * (b - a)
                if x0 - pad < p[0] < x1 + pad and y0 - pad < p[1] < y1 + pad:
                    bad.append((t.get_text(), "line"))
                    break
        for p, rad in sc.points:
            nx, ny = np.clip(p[0], x0, x1), np.clip(p[1], y0, y1)
            if np.hypot(p[0] - nx, p[1] - ny) < rad * 0.6 + pad:
                bad.append((t.get_text(), f"point at {p.round(2)}"))
    fb = fig.bbox
    allb = [t.get_window_extent(rend) for t in texts] + [lg.get_window_extent(rend) for lg in legs]
    clipped = [i for i, b in enumerate(allb) if b.x0 < fb.x0 - 0.5 or b.x1 > fb.x1 + 0.5
               or b.y0 < fb.y0 - 0.5 or b.y1 > fb.y1 + 0.5]
    return bad, clipped


if __name__ == "__main__":
    seed = 0
    while True:
        try:
            fig, ax, texts, sym_labels, legs, sc = build(seed)
        except RuntimeError:
            seed += 1
            continue
        bad, clipped = check(fig, ax, texts, sym_labels, legs, sc)
        if (not bad and not clipped) or seed > 40:
            break
        plt.close(fig)
        seed += 1
    print("seed", seed, "problems:", bad, clipped)
    fig.savefig(sys.argv[1])
    if len(sys.argv) > 2:
        fig.savefig(sys.argv[2], dpi=300)
