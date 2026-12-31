"""Legibility checks for the evaluation figures (12-31): overlapping text and labels that cross a panel's frame.

overlaps(fig) lists every pair of visible, non-empty text artists whose boxes intersect by more than `tol` points in both
directions (tick labels, titles, axis labels, annotations, legend entries and text placed by the scripts).
inside(fig, texts, ax_of) lists texts whose box sticks out of the panel that they label horizontally.
"""
import itertools


def _texts(fig):
    """every drawn, non-empty text: tick labels inside the view interval, titles, axis labels, texts, legends"""
    out = []
    def add(t):
        if t is not None and t.get_visible() and t.get_text().strip():
            out.append(t)
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            span = hi - lo
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if lo - 1e-9 * span <= tick.get_loc() <= hi + 1e-9 * span:
                    add(tick.label1)
                    add(tick.label2)
            add(axis.label)
        for t in (ax.title, ax._left_title, ax._right_title):
            add(t)
        for t in ax.texts:
            add(t)
        if ax.get_legend() is not None:
            for t in ax.get_legend().get_texts():
                add(t)
    for t in fig.texts:
        add(t)
    for leg in fig.legends:
        for t in leg.get_texts():
            add(t)
    return out


def overlaps(fig, tol=0.5):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    k = 72.0 / fig.dpi
    boxes = [(t, t.get_window_extent(r)) for t in _texts(fig)]
    bad = []
    for (a, ba), (b, bb) in itertools.combinations(boxes, 2):
        w = (min(ba.x1, bb.x1) - max(ba.x0, bb.x0)) * k
        h = (min(ba.y1, bb.y1) - max(ba.y0, bb.y0)) * k
        if w > tol and h > tol:
            bad.append((a.get_text(), b.get_text(), round(w, 1), round(h, 1)))
    return bad


def inside(fig, pairs, pad=0.5):
    """pairs: (text, axes); returns the texts that cross their panel's left or right frame"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    k = 72.0 / fig.dpi
    bad = []
    for t, ax in pairs:
        bt, ba = t.get_window_extent(r), ax.get_window_extent(r)
        if (bt.x0 - ba.x0) * k < pad or (ba.x1 - bt.x1) * k < pad:
            bad.append((t.get_text(), round((bt.x0 - ba.x0) * k, 1), round((ba.x1 - bt.x1) * k, 1)))
    return bad


def min_gaps(fig, pairs):
    """pairs: (text, axes); smallest horizontal gap in points between neighboring texts on the same line of a panel"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    k = 72.0 / fig.dpi
    by_ax = {}
    for t, ax in pairs:
        by_ax.setdefault(id(ax), []).append(t.get_window_extent(r))
    out = []
    for boxes in by_ax.values():
        boxes.sort(key=lambda b: b.x0)
        for i, a in enumerate(boxes):       # nearest text to the right on the same line, where texts read as one string
            right = [b for b in boxes[i + 1:] if abs(b.y0 - a.y0) * k < 1.0]
            if right:
                out.append((right[0].x0 - a.x1) * k)
    return min(out) if out else None


def ytick_clearance(fig):
    """smallest horizontal distance in points between a y tick label and the right frame of the panel to its left"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    k = 72.0 / fig.dpi
    axes = [ax for ax in fig.axes if ax.get_visible()]
    frames = [ax.get_window_extent(r) for ax in axes]
    best = None
    for ax in axes:
        lo, hi = sorted(ax.yaxis.get_view_interval())
        for tick in ax.yaxis.get_major_ticks():
            t = tick.label1
            if not (t.get_visible() and t.get_text().strip()) or not (lo <= tick.get_loc() <= hi):
                continue
            bt = t.get_window_extent(r)
            for fr in frames:
                if fr.x1 <= bt.x0 + 0.5 and fr.y0 < bt.y1 and fr.y1 > bt.y0:   # a frame to the left at the same height
                    d = (bt.x0 - fr.x1) * k
                    best = d if best is None or d < best else best
    return best
