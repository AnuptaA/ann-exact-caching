"""Write data/results_<figure>.json: the part of the result files one figure reads.

  RECAL_SOURCE=bucket RECAL_BUCKET=<bucket> python make_data.py eval-tk [...]

Runs the figure's command while recording every result file the scripts open
and which fields they touch, then stores only those fields.
"""
import json
import runpy
import sys
from pathlib import Path

import numpy as np

import data_v2 as D

sys.modules["data"] = D
import drift_v2  # noqa: E402

HERE = Path(__file__).resolve().parent
COMMANDS = {
    "eval-hitrate": ["preview_a.py", "f1a"],
    "eval-system": ["preview_a.py", "f2"],
    "eval-robustness": ["preview_b.py", "rb"],
    "eval-scaling": ["preview_b.py", "f6"],
    "eval-ablation": ["preview_c.py", "f7a"],
    "eval-tk": ["preview_c.py", "f8b"],
    "eval-lance": ["preview_c.py", "ta"],
    "eval-sens": ["preview_c.py", "tb"],
}


class Used:
    """access record shared by the tracked containers"""
    def __init__(self, raw):
        self.raw = raw
        self.kids = {}
        self.keys = set()
        self.whole = False
        self.extra = {}


def stub(v):
    return {} if isinstance(v, dict) else [] if isinstance(v, list) else scrub(v)


def scrub(v):
    """absolute paths of the machine that ran the experiment are not kept"""
    return "" if isinstance(v, str) and v.startswith("/") else v


class TD(dict):
    def __init__(self, raw):
        dict.__init__(self, raw)
        self._u = Used(raw)

    def _wrap(self, k, v):
        if not isinstance(v, (dict, list)):
            return v
        if k not in self._u.kids:
            self._u.kids[k] = wrap(v)
        return self._u.kids[k]

    def __getitem__(self, k):
        v = dict.__getitem__(self, k)
        self._u.keys.add(k)
        return self._wrap(k, v)

    def get(self, k, default=None):
        self._u.keys.add(k)
        return self[k] if dict.__contains__(self, k) else default

    def __contains__(self, k):
        self._u.keys.add(k)
        return dict.__contains__(self, k)

    def _all(self):
        self._u.whole = True
        for k, v in dict.items(self):
            self._wrap(k, v)

    def __iter__(self):
        self._all()
        return dict.__iter__(self)

    def __len__(self):
        self._all()
        return dict.__len__(self)

    def keys(self):
        self._all()
        return dict.keys(self)

    def items(self):
        self._all()
        return [(k, self._u.kids.get(k, v)) for k, v in dict.items(self)]

    def values(self):
        self._all()
        return [self._u.kids.get(k, v) for k, v in dict.items(self)]


class TL(list):
    def __init__(self, raw):
        list.__init__(self, raw)
        self._u = Used(raw)

    def _wrap(self, i, v):
        if not isinstance(v, (dict, list)):
            return v
        if i not in self._u.kids:
            self._u.kids[i] = wrap(v)
        return self._u.kids[i]

    def _all(self):
        self._u.whole = True
        for i, v in enumerate(list.__iter__(self)):
            self._wrap(i, v)

    def __getitem__(self, i):
        if isinstance(i, slice):
            idx = range(*i.indices(list.__len__(self)))
            self._u.keys.update(idx)
            return [self[j] for j in idx]
        i = i + list.__len__(self) if i < 0 else i
        v = list.__getitem__(self, i)
        self._u.keys.add(i)
        return self._wrap(i, v)

    def __iter__(self):
        self._all()
        return iter([self._u.kids.get(i, v) for i, v in enumerate(list.__iter__(self))])

    def __reversed__(self):
        return reversed(list(iter(self)))

    def __len__(self):
        self._u.whole = True
        return list.__len__(self)

    def __contains__(self, x):
        return x in list(iter(self))

    def __array__(self, dtype=None, copy=None):
        self._all()
        return np.array(self._u.raw, dtype=dtype)


def wrap(v):
    return TD(v) if isinstance(v, dict) else TL(v)


def prune(x):
    if not isinstance(x, (TD, TL)):
        return scrub(x)
    u = x._u
    if isinstance(x, TD):
        keys = list(u.raw) if u.whole else [k for k in u.raw if k in u.keys]
        return {**{k: prune(u.kids[k]) if k in u.kids else stub(u.raw[k]) for k in keys}, **u.extra}
    n = len(u.raw) if u.whole else max(u.keys, default=-1) + 1
    out = []
    for i in range(n):
        if i in u.kids:
            out.append(prune(u.kids[i]))
        elif u.whole or i in u.keys:
            out.append(stub(u.raw[i]))
        else:
            out.append(None)
    return out


rec = {k: {} for k in ("json", "mean", "exists", "listing", "t02", "perq")}
tracked = {}
missing = set()
def timing_means(t):
    out = orig["means"](t._u.raw if isinstance(t, TD) else t)
    if isinstance(t, TD):
        t._u.extra = dict(dt_mean=out[0], hit_mean=out[1])
    return out


orig = dict(means=D.timing_means, read=D._read_json, npget=D.npget, exists=D._exists, live=D._live, t02=D._t02_timed,
            perq=drift_v2.from_perq)


def read_json(key):
    d = orig["read"](key)
    if d is None:
        return None
    if not isinstance(d, (dict, list)):
        return d
    t = wrap(d)
    tracked.setdefault(key, []).append(t)
    return t


def npget(key):
    x = orig["npget"](key)
    if x is not None:
        rec["mean"][key] = float(np.mean(x))
    return x


def exists(key):
    rec["exists"][key] = r = orig["exists"](key)
    return r


def live(prefix):
    rec["listing"][prefix] = r = orig["live"](prefix)
    return r


def t02(ds, cell, b, setting):
    rec["t02"][f"{cell}|{b:g}|{setting}"] = r = orig["t02"](ds, cell, b, setting)
    return r


def perq(key, t, n):
    out = orig["perq"](key, t, n)
    rec["perq"][drift_v2.P + key] = dict(t=[float(x) for x in t], n=[float(x) for x in n],
                                  **{k: [float(x) for x in out[k]] for k in ("hit", "ret", "sv", "rs")})
    return out


def main(fig):
    D.timing_means, D._read_json, D.npget, D._exists, D._live, D._t02_timed = timing_means, read_json, npget, exists, live, t02
    drift_v2.from_perq = perq
    sys.argv = COMMANDS[fig]
    sys.path.insert(0, str(HERE))
    runpy.run_path(str(HERE / COMMANDS[fig][0]), run_name="__main__")
    for key, ts in tracked.items():
        p = None
        for t in ts:
            p = prune(t) if p is None else D.merge(p, prune(t))
        rec["json"][key] = p
    out = HERE / "data" / f"results_{fig}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rec, separators=(",", ":")))
    print(f"wrote {out.name} {out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main(sys.argv[1])
