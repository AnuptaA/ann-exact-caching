"""Read-only count of (insert, ball) pairs at a large insert batch: the simulator's brute-force check against every entry
center (Sim._insert_into_rows) against ReCal's center-graph lookup (CoreCache._apply_inserts), on the same state. Also follows the
brute-only pairs: whether they ever enter a cached list and whether a re-added entry copies one. Hooks only; no cache file is edited.
Usage: insert_pairs.py <online_sim.py arguments> (writes insert_pairs.json next to --out)."""
import json
import sys
from pathlib import Path

import numpy as np

from simulations.approximate_hits import core_cache as cc
from simulations.approximate_hits import online_sim as osim

S = {"min": 100000, "burst": False, "bf": None, "bo": {}, "stats": {}, "readds": [], "removed": set(), "sim": None}


def reset():
    S.update(burst=False, bf=None, bo={}, stats={}, readds=[], removed=set(), sim=None)
    for k in ("acc", "why", "order", "ins", "lists_before"):
        S.pop(k, None)


def brute_pairs(sim, ins):
    """(insert index, entry center, position in the entry's stored row, ball size) of every pair the brute force finds."""
    cache, D = sim.cache, sim.D
    cs = np.fromiter(cache.entries.keys(), dtype=np.int64, count=len(cache.entries))
    C = np.ascontiguousarray(np.asarray(D["q"][cs], np.float32))
    c_sq = (C * C).sum(axis=1)
    edge, drs = np.empty(len(cs), np.float32), {}
    for k, c in enumerate(cs.tolist()):
        row = D["rank"][c]
        ok = row >= 0
        d = ((np.asarray(D["db"][np.where(ok, row, 0)], np.float32) - D["q"][c]) ** 2).sum(axis=1)
        drs[c] = np.where(ok, d, np.inf).astype(np.float32)
        edge[k] = drs[c][min(cache.geo[c][1], len(row)) - 1]
    out = []
    chunk = max(256, min(8192, int(3e7 // len(cs))))
    for lo in range(0, len(ins), chunk):
        X = np.ascontiguousarray(np.asarray(D["db"][ins[lo:lo + chunk]], np.float32))
        d = osim.sq_dist(X, C, c_sq)
        ii, jj = np.nonzero(d <= edge[None, :])
        for i, j in zip(ii.tolist(), jj.tolist()):
            c = int(cs[j])
            pos = int(np.searchsorted(drs[c], d[i, j], side="left"))
            out.append((lo + i, c, pos, int(cache.geo[c][0]), float(d[i, j]), float(edge[j])))
    return out


def graph_pairs(cache, ins, wanted):
    """The accepted pairs of CoreCache._apply_inserts, replayed on copies; classifies the wanted (brute) pairs it rejects."""
    cs = np.fromiter(cache._lists.keys(), dtype=np.int64, count=len(cache._lists))
    C = np.asarray(cache._q[cs], np.float32)
    lists = {int(c): cache._lists[int(c)]["L"].copy() for c in cs}
    nbs = {int(c): cache._lists[int(c)]["nb"] for c in cs}
    outer = np.array([cache._radius_to(int(c), lists[int(c)][-1]) if len(lists[int(c)]) else -1.0 for c in cs])
    row_of = {int(c): i for i, c in enumerate(cs)}
    acc, why = [], {}
    for k, v in enumerate(ins.tolist()):
        x = np.asarray(cache._db[v], np.float32)
        found = cache.core.center_search(x, cache.insert_m, cache.insert_ef)
        idx = np.array([row_of[c] for c in found if c in row_of], dtype=np.int64)
        if not len(idx):
            for c in wanted.get(k, ()):
                why[(k, c)] = "graph_miss"
            continue
        d = np.sqrt(((C[idx] - x) ** 2).sum(axis=1))
        ok = d <= outer[idx]
        done = set()
        for i, dv in zip(idx[ok].tolist(), d[ok].tolist()):
            c = int(cs[i])
            L = lists[c]
            diff = np.asarray(cache._db[L], np.float32) - np.asarray(cache._q[c], np.float32)
            dl = np.sqrt((diff ** 2).sum(axis=1))
            pos = int(np.searchsorted(dl, dv, side="right"))
            acc.append((k, c, pos, nbs[c]))
            done.add(c)
            L = np.insert(L, pos, v)[:cache.R]
            lists[c] = L
            nbs[c] = min(cache.entries[c], len(L))
            outer[i] = cache._radius_to(c, L[-1])
        for c in wanted.get(k, ()):
            if c in done:
                continue
            j = row_of.get(c)
            if c not in set(found):
                why[(k, c)] = "graph_miss"
            else:
                why[(k, c)] = "edge" if j is not None else "not_in_lists"
    return acc, why


def install(min_burst=100000):
    S["min"] = min_burst
    orig_rows, orig_apply = osim.Sim._insert_into_rows, cc.CoreCache._apply_inserts
    orig_init, orig_events = cc.CoreCache._init_list, osim.Sim.apply_events
    orig_remove = cc.CoreCache.remove

    def rows(self, ins):
        if len(ins) >= S["min"] and not S["burst"]:
            S["bf"] = brute_pairs(self, np.asarray(ins))
            S["ins"] = np.asarray(ins).copy()
        return orig_rows(self, ins)

    def apply(self, ins, touched, shrink):
        if S["bf"] is not None and not S["burst"] and len(ins) >= S["min"]:
            order = {int(v): k for k, v in enumerate(np.asarray(ins).tolist())}
            wanted = {}
            for i, c, *_ in S["bf"]:
                k = order.get(int(S["ins"][i]))
                if k is not None:
                    wanted.setdefault(k, []).append(c)
            S["acc"], S["why"] = graph_pairs(self, np.asarray(ins), wanted)
            S["order"] = order
            S["lists_before"] = {c: len(e["L"]) for c, e in self._lists.items()}
        return orig_apply(self, ins, touched, shrink)

    def events(self, s):
        n = orig_events(self, s)
        if S["bf"] is not None and not S["burst"] and "acc" in S:
            S["burst"] = True
            S["sim"] = self
            finish_burst(self)
        return n

    def init_list(self, c):
        orig_init(self, c)
        if S["burst"] and int(c) in S["removed"]:
            bo = S["bo"].get(int(c), set())
            e = self._lists[int(c)]
            hit = [(int(v), p < e["nb"]) for p, v in enumerate(e["L"].tolist()) if v in bo]
            S["readds"].append({"c": int(c), "bo_pairs": len(bo), "copied": len(hit),
                                "copied_in_ball": sum(b for _, b in hit)})
        S["removed"].discard(int(c))

    def remove(self, c):
        S["removed"].add(int(c))
        return orig_remove(self, c)

    osim.Sim._insert_into_rows, cc.CoreCache._apply_inserts, cc.CoreCache._init_list = rows, apply, init_list
    osim.Sim.apply_events, cc.CoreCache.remove = events, remove


def finish_burst(sim):
    ins = S["ins"]
    acc = {(k, c) for k, c, *_ in S["acc"]}
    order_inv = {k: int(v) for v, k in S["order"].items()}
    brute = {(S["order"][int(ins[i])], c): (pos, nb, d, e) for i, c, pos, nb, d, e in S["bf"]}
    only = {p: v for p, v in brute.items() if p not in acc}
    both = len(brute) - len(only)
    ball = lambda pos, nb: pos < nb
    cause = {}
    for p in only:
        cause[S["why"].get(p, "other")] = cause.get(S["why"].get(p, "other"), 0) + 1
    ins_with_only = len({k for k, _ in only})
    cache = sim.cache
    in_lists = in_parts = 0
    for (k, c), (pos, nb, d, e) in only.items():
        v = order_inv[k]
        S["bo"].setdefault(c, set()).add(v)
        if c in cache._lists and v in set(cache._lists[c]["L"].tolist()):
            in_lists += 1
        parts = cache._parts.get(int(c))
        if parts is not None and (v in set(parts[0].tolist()) or v in set(parts[1].tolist())):
            in_parts += 1
    S["stats"] = {
        "inserts": int(len(ins)), "entries": len(cache.entries),
        "brute_pairs": len(brute), "graph_pairs": len(S["acc"]), "both": both, "brute_only": len(only),
        "graph_only": len({(k, c) for k, c, *_ in S["acc"]} - set(brute)),
        "inserts_with_brute_only": ins_with_only, "share_inserts_with_brute_only": ins_with_only / max(len(ins), 1),
        "brute_ball": sum(ball(p, n) for p, n, *_ in brute.values()),
        "brute_shell": sum(not ball(p, n) for p, n, *_ in brute.values()),
        "graph_ball": sum(ball(p, n) for _, _, p, n in S["acc"]),
        "graph_shell": sum(not ball(p, n) for _, _, p, n in S["acc"]),
        "brute_only_ball": sum(ball(p, n) for p, n, *_ in only.values()),
        "brute_only_shell": sum(not ball(p, n) for p, n, *_ in only.values()),
        "brute_only_cause": cause,
        "brute_only_in_lists_after_burst": in_lists, "brute_only_in_parts_after_burst": in_parts,
    }


def report(path):
    st = dict(S["stats"])
    ra = S["readds"]
    st["readds_after_burst"] = len(ra)
    st["readds_with_brute_only_pairs"] = sum(1 for r in ra if r["bo_pairs"])
    st["readds_copying_brute_only"] = sum(1 for r in ra if r["copied"])
    st["brute_only_copied_total"] = sum(r["copied"] for r in ra)
    st["brute_only_copied_in_ball"] = sum(r["copied_in_ball"] for r in ra)
    Path(path).write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1))


def main():
    out = sys.argv[sys.argv.index("--out") + 1]
    install()
    osim.main()
    report(Path(out) / "insert_pairs.json")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    main()
