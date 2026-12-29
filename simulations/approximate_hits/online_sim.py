#!/usr/bin/env python3
#-------------------------------------------------------------------------------
"""
Online simulator (fixed database, fixed k, workload streams).

Inputs from online_prepare.py: exact top-R database ids of every query (the
backend's answers and the ground truth), query streams (random order, an
abrupt workload shift between two groups of query clusters, or a trace).

Cache: entries = (center query, K, its exact top-K ids); one entry per center.
Memory = distinct cached vectors + shell sample (b-bit vectors, b / 32 each).
Shell sample: uncached ids at ranks K+1..R around each entry's center, each
kept iff a fixed per-vector uniform draw is < p.

Serve decision: 7 features against the current cache (relative offset and
size for the 3 best-fitting balls, log1p intruder count), logistic model fit
once at warm-up, serve from cache iff score >= lambda; else miss -> backend.
Retention of a served query = fraction of its true top-k that is cached.

Labels: every miss has its backend answer (free); each served query is
audited (sent to the backend too) with probability a. Calibration data =
the (score, retention) pairs of all misses (weight 1) and audited hits
(weight 1 / a), computed at serve time against the cache then in force,
among the last --cal-span queries since the last reset; lambda = weighted
normal lower bound, fixed order (threshold_selection.select_weighted).

Warm-up (all methods): the first W0 queries all go to the backend (top-R);
split into candidate / scoring / fit / calibration parts; greedy cache of f M
vectors plus a shell sample filling the rest of the budget M; model fit;
lambda on the calibration part.

Methods after warm-up (batches of B queries; cache and lambda change only
between batches):
  static   nothing changes (no recalibration, no tests)
  greedy   the warm-up cache; lambda recalibrated every batch
  lru      every miss becomes an entry with K = K_lru (top-R fetched for the
           shell); least recently used entries are evicted to fit M; lambda
           recalibrated every batch
  ogreedy  continuous greedy (11-14): every batch, greedy on the recent misses
           (fully labeled) adds new entries (any K) and grows existing ones,
           evicting by credit per vector or LRU (see ogreedy_update); lambda
           recalibrated every batch
  aker, qvcache   external baselines (online_baselines.py)

Detection (greedy, lru; --detect, any subset), after every batch, each test
at level delta_alarm / (m j (j + 1)) for the j-th check since the last reset
(m enabled tests; jointly valid over the run):
  score      two-sample KS test, scores of the last --drift-queries queries
             vs the earlier scores since the last reset (label-free)
  retention  Hoeffding upper bound on the last --drift-window audited served
             queries' retention is < T
  hitrate    two-proportion z test, share of scores >= lambda, same samples
             as the score test
An alarm resets calibration (only labels after the alarm are used; nothing
is served until two arrive) and the rebuild window.

Response (--response): recal = the reset only; rebuild (greedy) = also
shadow rebuild checks at --alarm-checks queries after each alarm: build a
proposal on half of the window's labeled queries, compare oracle hits with
the current cache on the other half, install a cache built from all of them
iff >= (1 + g) better; a held-out share of the window calibrates it.

Reference: --oracle-cal labels every query for calibration at no cost.

Backend work is counted separately: top-k searches (misses, audited served
queries), top-R searches (warm-up, rebuild candidates, LRU insertions), and
vectors fetched into the cache or sample. Writes <out>/<method><tag>.json.
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from statistics import NormalDist

sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np

from simulations.approximate_hits.eval_core import quantize
from simulations.approximate_hits.eval_generalize import fit_model
from simulations.approximate_hits.greedy_population import GreedyPopulator, hits_from_histograms
from simulations.approximate_hits.presets import PRESETS
from simulations.approximate_hits.threshold_selection import neff_at, select_weighted, threshold_grid, start_from_fit

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

ESCI = Path("datasets/esci/data_vectors")
K_VALUES = (10, 20, 50, 100, 200, 500)
K_LIMIT = [None]        # --max-ball-k: largest ball size greedy may choose (None = all of K_VALUES)
N_BALLS = 3
POOR_FIT = 10.0
EPS = 1e-12
CHUNK = 1024
SCAN = (1000, 2000, 5000, 10000, 20000)   # retention test windows (queries)

#-------------------------------------------------------------------------------


def maintenance_cpu(cost, n_queries):
    """CPU ms per query spent on cache upkeep: exchange (without the oracle diagnostic), calibration, database updates."""
    parts = {
        "exchange": sum(m["repop_cpu_s"] - m["diag_cpu_s"] for m in cost.get("maint", [])),
        "calibration": sum(cost.get("calib_cpu_s", [])),
        "updates": sum(u["cpu_s"] for u in cost.get("updates", [])),
    }
    per_query = {k: 1e3 * v / max(n_queries, 1) for k, v in parts.items()}
    return {"ms_per_query": sum(per_query.values()), "components_ms_per_query": per_query}


def git_commit():
    """HEAD of the code's checkout, with -dirty when tracked files differ; unknown outside git."""
    import subprocess
    here = str(Path(__file__).parent)
    try:
        head = subprocess.check_output(["git", "-C", here, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "-C", here, "diff", "--quiet", "HEAD"], stderr=subprocess.DEVNULL) != 0
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")


def sq_dist(a, b, b_sq):
    """Squared Euclidean distances (float32), clipped at 0."""
    d = (a * a).sum(axis=1)[:, None] + b_sq[None, :] - 2.0 * (a @ b.T)
    return np.maximum(d, 0.0)


def db_view(D):
    """Fill defaults for a fixed database: ranking = top-R lists, every
    vector present. What the backend returns for each query: D["rank"] =
    its deep list (top-R, asked when building cache entries and shells) and
    D["answer"] = its top-k answer (misses, audits); both exact unless an
    approximate backend is used. D["truth"] = the exact ranking, used only
    to evaluate."""
    if "rank" not in D:
        D["rank"] = D["top"]
    D.setdefault("answer", D["rank"])
    D.setdefault("truth", D["rank"])
    if "present" not in D:
        D["present"] = np.ones(len(D["db"]), dtype=bool)
    D.setdefault("short", [0])
    return D


def approximate_rows(rows, recall, seed=123, chunk=4096):
    """Backend answer lists from exact ranked rows: the index misses each
    database vector independently with probability 1 - recall for each
    query (a fixed draw per query and rank position), and returns the best
    of the vectors it sees, still in order. Recall at any k is then 1 -
    miss probability (a surviving true top-k vector is always inside the
    returned top-k). Rows keep their width; the tail is padded with -1."""
    out = np.empty_like(rows)
    rng = np.random.default_rng(seed)
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        drop = (rng.random(r.shape) < 1.0 - recall) | (r < 0)
        order = np.argsort(drop, axis=1, kind="stable")
        o = np.take_along_axis(r, order, axis=1)
        keep = (~drop).sum(axis=1)
        o[np.arange(r.shape[1])[None, :] >= keep[:, None]] = -1
        out[s:s + chunk] = o
    return out


def measured_recall(truth_rows, answer_rows, k, n=20000, seed=0):
    """Mean share of the exact top-k (first k ids of each truth row) found
    in the first k ids of the answer row, on a sample of queries."""
    idx = np.random.default_rng(seed).choice(len(truth_rows), min(n, len(truth_rows)),
                                             replace=False)
    t, a = truth_rows[idx, :k], answer_rows[idx, :k]
    return float(np.mean([len(np.intersect1d(x, y)) / k for x, y in zip(t, a)]))


def debt_auto_budget(y, w, T, rate, arl0, rule="cusum", B0=60.0, ref_sd=0.15):
    """11-28 noise-scaled debt budget. The debt is a one-sided CUSUM over audited hits with steps X = (T - y) / rate (y = the hit's
    retention); in control E[y] = T + margin, so the steps have mean -mu < 0 and variance s2. Siegmund's approximation of the CUSUM's
    average run length to a false alarm, ARL(h) = (exp(2 mu b / s2) - 1 - 2 mu b / s2) / (2 mu^2 / s2) with b = h + 1.166 sqrt(s2), is
    solved for the stop level h with ARL(h) = arl0; the budget is h plus one worst-case charge (T / rate: the stop rule keeps that much
    headroom). mu and s2 come from the would-be hits' retentions y (weights w) in the calibration labels. Clamped to [2, 60] x T / rate."""
    w = np.asarray(w, float)
    w = w / w.sum()
    my = float((w * y).sum())
    vy = float((w * (np.asarray(y, float) - my) ** 2).sum())
    mu, s2 = (my - T) / rate, max(vy, 1e-6) / rate ** 2
    wmax = T / rate
    if rule == "var":
        # 11-28: the stop level scaled by the variance of per-hit retention relative to a typical k = 10 cell (ref_sd), B0 at ref_sd.
        # With the calibration's margin held fixed, a floored random walk's chance of reaching h depends on h x margin / variance,
        # so this keeps the needless-stop rate of B0 at k = 10; it avoids the margin estimate, which the calibration labels make
        # thin and noisy (0.007-0.025 above T at the warm-up), and which the CUSUM formula below is very sensitive to.
        h = (B0 - wmax) * max(vy, 1e-6) / ref_sd ** 2
        B = float(np.clip(h + wmax, 2 * wmax, 60 * wmax))
        return B, {"mean_y": my, "sd_y": float(np.sqrt(vy)), "step_mean": -mu, "step_sd": float(np.sqrt(s2)), "stop_level": float(h),
                   "rule": "var"}
    if mu > 1e-9:
        def arl(h):
            b = h + 1.166 * np.sqrt(s2)
            x = 2 * mu * b / s2
            return (np.expm1(x) - x) / (2 * mu * mu / s2) if x < 700 else np.inf
        lo, hi = 0.0, 1.0
        while arl(hi) < arl0 and hi < 1e6:
            hi *= 2
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if arl(mid) < arl0 else (lo, mid)
        h = hi
    else:                                   # no margin: the zero-drift limit, ARL ~ (h + 1.166 sd)^2 / s2
        h = np.sqrt(s2) * (np.sqrt(arl0) - 1.166)
    B = float(np.clip(h + wmax, 2 * wmax, 60 * wmax))
    return B, {"mean_y": my, "sd_y": float(np.sqrt(vy)), "step_mean": -mu, "step_sd": float(np.sqrt(s2)), "stop_level": float(h)}


def topk_present(D, qidx, n, key="rank"):
    """First n present ids of each query's list: the backend's deep list
    (key "rank"), its top-k answer ("answer") or the exact ranking
    ("truth"); with an exact backend
    both are the exact top-n of the current database. Rows with fewer than
    n present ids are padded with their last present id and counted in
    D["short"]."""
    R = D[key][np.asarray(qidx)]
    m = (R >= 0) & D["present"][np.maximum(R, 0)]
    c = np.cumsum(m, axis=1)
    sel = m & (c <= n)
    cnt = sel.sum(axis=1)
    if (cnt == n).all():
        return R[sel].reshape(len(R), n)
    D["short"][0] += int((cnt < n).sum())
    out = np.empty((len(R), n), dtype=R.dtype)
    for i in range(len(R)):
        ids = R[i][sel[i]]
        if not len(ids):
            ids = R[i][:1]
        out[i] = np.r_[ids, np.full(n - len(ids), ids[-1])]
    return out


class Cache:
    """Cache entries plus shell sample; the database may change.

    An entry (center c, K) is a ball: center c, radius = distance to its K-th
    present neighbor when the entry was added. Members = present vectors
    inside the ball, i.e. present ids in the prefix of c's ranking up to that
    neighbor; its shell = present ids after it up to the R-th present
    neighbor at creation. With --maintain (default) inserts inside a ball
    become members and deleted vectors leave, so every ball stays exact;
    without, the member and shell sets are frozen at creation (deleted
    vectors still leave: a cache never returns a deleted vector).
    """

    def __init__(self, D, k, R, bits, budget, maintain=True):
        self.D = db_view(D)
        self.k, self.R, self.bits, self.budget = k, R, bits, budget
        self.maintain = maintain
        self.shell_scope = "all"     # intruder count over the whole shell sample, or "balls"
        self.shell_balls = 3         # how many best-fitting balls (scope "balls")
        self.n_db = len(D["db"])
        self.entries = {}          # center query -> K
        self.geo = {}              # center -> (ball prefix end, shell prefix end, radius)
        self.frozen = {}           # center -> (ball ids, shell ids) without maintenance
        self.p = 0.0
        self.last_used = {}
        self.shallow = set()       # centers of recency-segment entries (no shell; doc 9ar)
        self._fetched = 0
        self._count = np.zeros(self.n_db, dtype=np.int32)
        self._shell = np.empty(0, dtype=np.int64)
        self._members_dirty = True
        self._dirty = True

    # -- membership --------------------------------------------------------

    def add(self, c, K, shallow=False):
        """Add (or resize) an entry; vectors already cached are not refetched. shallow (doc 9ar, recency
        segment): the entry is the miss's ordinary top-k answer only, no deep list, so it has no shell."""
        row = self.D["rank"][c]
        pres = (row >= 0) & self.D["present"][np.maximum(row, 0)]
        cum = np.cumsum(pres)
        pe = int(np.searchsorted(cum, K)) + 1 if cum[-1] >= K else len(row)
        ps = int(np.searchsorted(cum, self.R)) + 1 if cum[-1] >= self.R else len(row)
        ps = pe if shallow else max(ps, pe)
        if shallow:
            self.shallow.add(c)
        else:
            self.shallow.discard(c)
        kth = row[pe - 1]
        rad = float(np.sqrt(((self.D["q"][c] - self.D["db"][kth]) ** 2).sum()))
        self.entries[c] = K
        self.geo[c] = (pe, ps, rad)
        if not self.maintain:
            self.frozen[c] = (row[:pe][pres[:pe]], row[pe:ps][pres[pe:ps]])
        self._members_dirty = self._dirty = True

    def regeo(self, c):
        """11-26: database changes keep an entry's ball at K present vectors (and its ball + shell at R): the ball's radius shrinks when
        vectors join and grows when they leave, instead of keeping the radius and letting the ball grow without bound."""
        self.add(c, self.entries[c], shallow=c in self.shallow)

    def remove(self, c):
        self.entries.pop(c)
        self.geo.pop(c)
        self.frozen.pop(c, None)
        self.last_used.pop(c, None)
        self.shallow.discard(c)
        self._members_dirty = self._dirty = True

    def replace(self, entries):
        """Swap to a new entry set (vectors kept across the swap are not
        refetched)."""
        for c, K in entries.items():
            if self.entries.get(c) != K:
                self.add(c, K)
        for c in [c for c in self.entries if c not in entries]:
            self.remove(c)

    def data_changed(self, ids=None):
        """The database changed (inserts / deletes): recompute membership."""
        self._members_dirty = self._dirty = True

    def _ball_shell(self, c):
        if self.maintain:
            pe, ps, _ = self.geo[c]
            row = self.D["rank"][c]
            return row[:pe], row[pe:ps]
        return self.frozen[c]

    def _update_members(self):
        if not self._members_dirty:
            return
        present = self.D["present"]
        balls, shells = [], []
        for c in self.entries:
            b, s = self._ball_shell(c)
            balls.append(b)
            shells.append(s)
        old = self._count > 0
        if balls:
            b = np.concatenate(balls)
            b = b[(b >= 0)]
            b = b[present[b]]
            self._count = np.bincount(b, minlength=self.n_db).astype(np.int32)
            s = np.unique(np.concatenate(shells))
            s = s[s >= 0]
            self._shell = s[present[s] & (self._count[s] == 0)]
        else:
            self._count = np.zeros(self.n_db, dtype=np.int32)
            self._shell = np.empty(0, dtype=np.int64)
        self._fetched += int(((self._count > 0) & ~old).sum())
        self._members_dirty = False

    @property
    def vectors_fetched(self):
        self._update_members()
        return self._fetched

    @property
    def ref(self):
        self._update_members()
        return self._count

    @property
    def cached(self):
        return self.ref > 0

    def n_cached(self):
        return int((self.ref > 0).sum())

    def members(self, c):
        b, _ = self._ball_shell(c)
        b = b[b >= 0]
        return b[self.D["present"][b]]

    # -- shell sample ------------------------------------------------------

    def shell_ids(self):
        self._update_members()
        return self._shell

    def set_p_to_fill(self):
        """Largest p (<= 1) such that cache + sample fits the budget."""
        full = len(self.shell_ids()) * self.bits / 32
        room = self.budget - self.n_cached()
        self.p = float(np.clip(room / full, 0.0, 1.0)) if full > 0 else 0.0
        self._dirty = True

    def memory(self):
        """Cached vectors + sample vector-equivalents (no array rebuild)."""
        sid = self.shell_ids()
        n_samp = int((self.D["draw"][sid] < self.p).sum())
        return self.n_cached() + n_samp * self.bits / 32

    # -- arrays for features -----------------------------------------------

    def prepare(self):
        self._update_members()
        if not self._dirty:
            return
        db, Q = self.D["db"], self.D["q"]
        self.cached_ids = np.flatnonzero(self._count > 0)
        self.cv = db[self.cached_ids]
        self.cv_sq = (self.cv * self.cv).sum(axis=1)
        self.centers = np.array(list(self.entries), dtype=np.int64)
        cq = Q[self.centers]
        self.cq, self.cq_sq = cq, (cq * cq).sum(axis=1)
        self.radius = np.array([self.geo[c][2] for c in self.centers], dtype=np.float64)
        sid = self._shell
        self.samp_ids = sid[self.D["draw"][sid] < self.p]
        sv = quantize(db[self.samp_ids].astype(np.float64), self.bits).astype(np.float32) \
            if len(self.samp_ids) else np.zeros((0, db.shape[1]), np.float32)
        self.sv, self.sv_sq = sv, (sv * sv).sum(axis=1)
        # each entry's own sampled shell vectors, as positions in samp_ids
        # (for --shell-scope balls: count intruders only among the shells of
        # the best-fitting balls)
        present, draw = self.D["present"], self.D["draw"]
        self.entry_samp = []
        for c in self.centers:
            _, sh = self._ball_shell(int(c))
            sh = sh[sh >= 0]
            sh = sh[present[sh] & (self._count[sh] == 0) & (draw[sh] < self.p)]
            self.entry_samp.append(np.searchsorted(self.samp_ids, sh))
        self._dirty = False

    def scores(self, qidx, model):
        """Model scores, features and the would-be served ids (CoreCache: exact repeats on the fast path
        score FAST_SCORE, doc 9ak)."""
        X, near = self.features(qidx)
        return model(X), X, near

    def features(self, qidx):
        """7 features, neighborhood radius and the k nearest cached ids."""
        self.prepare()
        Q, k = self.D["q"], self.k
        n = len(qidx)
        X = np.full((n, 2 * N_BALLS + 1), POOR_FIT, dtype=np.float64)
        near = np.empty((n, k), dtype=np.int64)
        if len(self.cv) < k:
            # fewer than k cached vectors: nothing can be served
            X[:, -1] = 0.0
            near[:] = 0
            return X, near
        for s in range(0, n, CHUNK):
            q = Q[qidx[s:s + CHUNK]]
            m = len(q)
            d2 = sq_dist(q, self.cv, self.cv_sq)
            part = np.argpartition(d2, k - 1, axis=1)[:, :k]
            near[s:s + m] = self.cached_ids[part]
            nr = np.sqrt(np.take_along_axis(d2, part, axis=1).max(axis=1)) + EPS
            de = np.sqrt(sq_dist(q, self.cq, self.cq_sq))
            fit = (nr[:, None] + de) / self.radius[None, :]
            t = min(N_BALLS, fit.shape[1])
            cand = (np.argpartition(fit, t - 1, axis=1)[:, :t] if t < fit.shape[1]
                    else np.tile(np.arange(t), (m, 1)))
            order = np.take_along_axis(cand, np.argsort(np.take_along_axis(fit, cand, axis=1),
                                                        axis=1), axis=1)
            rows = np.arange(m)
            for j in range(t):
                e = order[:, j]
                X[s:s + m, 2 * j] = de[rows, e] / self.radius[e]
                X[s:s + m, 2 * j + 1] = nr / self.radius[e]
            if not len(self.sv):
                cnt = np.zeros(m)
            elif self.shell_scope == "balls":
                # intruders among the sampled shell vectors of the best-fitting balls only
                cnt = np.zeros(m)
                ns = min(self.shell_balls, fit.shape[1])
                sel = (order[:, :min(ns, t)] if ns <= t
                       else np.argpartition(fit, ns - 1, axis=1)[:, :ns])
                for i in range(m):
                    pos = np.unique(np.concatenate([self.entry_samp[e] for e in sel[i]]))
                    if len(pos):
                        d2s = self.sv_sq[pos] - 2.0 * (self.sv[pos] @ q[i]) + (q[i] @ q[i])
                        cnt[i] = (d2s < nr[i] ** 2).sum()
            else:
                cnt = (sq_dist(q, self.sv, self.sv_sq) < (nr ** 2)[:, None]).sum(axis=1)
            # 11-26: the estimated number of intruders, count / p (as the core); unknown without a sample (p ~ 0): large
            X[s:s + m, -1] = np.log1p(cnt / self.p if self.p > 1e-3 else 1e4)
        return X, near

    def retention(self, qidx):
        """Share of each query's current top-k, as the backend answers it,
        that is cached (the label we can observe)."""
        return self.cached[topk_present(self.D, qidx, self.k, key="answer")].mean(axis=1)

    def served_retention(self, qidx, near, key="answer"):
        """Share of each query's top-k (the backend's answer, or "truth") contained in the answer the
        cache serves for it (near: its k nearest cached vectors). With an exact backend this equals
        retention() (a cached true top-k vector is among the k nearest cached ones)."""
        A = topk_present(self.D, qidx, self.k, key=key)
        return (np.asarray(near)[:, :, None] == A[:, None, :]).any(axis=2).mean(axis=1)

    def retention_exact(self, qidx):
        """Share of each query's exact top-k that is cached (evaluation
        only; equals retention() with an exact backend)."""
        return self.cached[topk_present(self.D, qidx, self.k, key="truth")].mean(axis=1)

    def mark_used(self, near_ids, t):
        """LRU: entries supplying any of the given vector ids were used at t."""
        if not len(near_ids) or not self.entries:
            return
        hit = np.zeros(self.n_db, dtype=bool)
        hit[near_ids.ravel()] = True
        for c in self.entries:
            if hit[self.members(c)].any():
                self.last_used[c] = t


#-------------------------------------------------------------------------------


def og_build_half(q):
    """ogreedy --og-split: a fixed half of the query ids (multiplicative hash) whose misses score
    candidates; the other half's misses calibrate (never the cache's own build data)."""
    q = np.asarray(q, dtype=np.int64)
    return (((q * 2654435761) >> 7) & 1) == 0


def first_occurrences(ids):
    """The ids of one list without repeats, in order (repeats come from padding of short deep lists)."""
    uniq, first = np.unique(ids, return_index=True)
    return ids if len(uniq) == len(ids) else ids[np.sort(first)]


def unique_rows(rows, fill):
    """Rows with repeated ids (padding of short answer lists) keep each id once; the repeats become fill, an id no
    vector has, so that a row never counts more than k distinct neighbours."""
    order = np.argsort(rows, axis=1, kind="stable")
    ranked = np.take_along_axis(rows, order, axis=1)
    repeat = np.zeros(rows.shape, dtype=bool)
    repeat[:, 1:] = ranked[:, 1:] == ranked[:, :-1]
    mask = np.zeros(rows.shape, dtype=bool)
    np.put_along_axis(mask, order, repeat, axis=1)
    return np.where(mask, fill, rows)


def greedy_entries(D, cand, score, score_w, budget, k, target):
    """Greedy cache (dict center -> K) and its oracle hits on the scoring set.

    cand: list of (center query, largest K whose top-K ids are known); each
    expands to the K_VALUES up to that K. Uses the current database.
    """
    D = db_view(D)
    kvals = tuple(K for K in K_VALUES if K <= (K_LIMIT[0] or max(K_VALUES)))
    centers = np.array([c for c, _ in cand], dtype=np.int64)
    kmax = max([km for _, km in cand] + [1])
    tops = topk_present(D, centers, min(kmax, max(kvals))) if len(centers) else None
    pairs = [(i, c, K) for i, (c, km) in enumerate(cand) for K in kvals if K <= km]
    n_db = len(D["db"])
    pop = GreedyPopulator([first_occurrences(tops[i, :K]) for i, _, K in pairs],
                          unique_rows(topk_present(D, score, k, key="answer"), n_db),
                          n_db + 1, k, target,
                          score_weights=np.asarray(score_w, dtype=np.int64))
    while pop.step(int(budget)) is not None:
        pass
    entries = {}
    for j in pop.selected:
        _, c, K = pairs[j]
        entries[int(c)] = max(entries.get(int(c), 0), K)
    return entries, int(pop.score_hits)


def oracle_hits(cache, score, score_w, k, target):
    counts = cache.cached[topk_present(cache.D, score, k, key="answer")].sum(axis=1)
    hist = np.bincount(counts, weights=score_w, minlength=k + 1).astype(np.int64)
    return int(hits_from_histograms(hist, target, k)[0])


def hits_of_entries(D, entries, score, score_w, k, target):
    """Oracle hits on a scoring set of a cache given as {center: K} (current
    database)."""
    D = db_view(D)
    cached = np.zeros(len(D["db"]), dtype=bool)
    if entries:
        cs = np.array(list(entries), dtype=np.int64)
        tops = topk_present(D, cs, max(entries.values()))
        for i, c in enumerate(cs):
            cached[tops[i, :entries[int(c)]]] = True
    counts = cached[topk_present(D, score, k, key="answer")].sum(axis=1)
    hist = np.bincount(counts, weights=score_w, minlength=k + 1).astype(np.int64)
    return int(hits_from_histograms(hist, target, k)[0])


def oracle_serve_mask(y, target, k, eligible=True):
    """Serve the queries with the highest true recall: the largest top-recall set whose mean recall is >= target.
    Same counting as the population (hits_from_histograms)."""
    y = np.asarray(y, dtype=float)
    out = np.zeros(len(y), bool)
    if not eligible or len(y) == 0:
        return out
    counts = np.rint(y * k).astype(np.int64)
    n_hits = int(hits_from_histograms(np.bincount(counts, minlength=k + 1), target, k)[0])
    out[np.argsort(-counts, kind="stable")[:n_hits]] = True
    return out


def hoeffding_upper(y, level):
    return float(np.mean(y) + np.sqrt(np.log(1 / level) / (2 * len(y))))


def two_prop_pvalue(x1, n1, x0, n0):
    """Two-sided p-value of the two-proportion z test (1.0 if degenerate)."""
    p = (x1 + x0) / (n1 + n0)
    if p <= 0 or p >= 1:
        return 1.0
    z = (x1 / n1 - x0 / n0) / np.sqrt(p * (1 - p) * (1 / n1 + 1 / n0))
    return float(2 * (1 - NormalDist().cdf(abs(z))))


REFIT_MIN_ROWS = 200


def parse_refit(spec):
    """--refit: ("none", 0) | ("after-stop", 0) | ("every", N)."""
    spec = (spec or "none").strip()
    if spec in ("none", "after-stop"):
        return spec, 0
    if spec.startswith("every:") and spec[6:].isdigit() and int(spec[6:]) > 0:
        return "every", int(spec[6:])
    raise SystemExit(f"--refit: none | after-stop | every:N, not {spec!r}")


class UpdateTimers:
    """CPU seconds per update step, exclusive of nested timed steps. Logging only."""

    def __init__(self):
        self.t = {}
        self.n_ins = 0
        self.n_del = 0
        self._kids = []
        self.in_insert = False

    def step(self, name):
        return _TimedStep(self, name)

    def wrap(self, obj, method, name):
        fn = getattr(obj, method)

        def timed(*args, **kwargs):
            with self.step(name() if callable(name) else name):
                return fn(*args, **kwargs)

        setattr(obj, method, timed)

    def take(self):
        out = {k: round(v, 6) for k, v in self.t.items()}
        out.update(n_ins=self.n_ins, n_del=self.n_del)
        self.t, self.n_ins, self.n_del = {}, 0, 0
        return out


class _TimedStep:
    def __init__(self, timers, name):
        self.timers, self.name = timers, name

    def __enter__(self):
        import time as _t
        self.c0 = _t.process_time()
        self.timers._kids.append(0.0)

    def __exit__(self, *exc):
        import time as _t
        total = _t.process_time() - self.c0
        kids = self.timers._kids.pop()
        self.timers.t[self.name] = self.timers.t.get(self.name, 0.0) + total - kids
        if self.timers._kids:
            self.timers._kids[-1] += total


class Sim:
    def __init__(self, D, stream, args):
        self.D, self.stream, self.a = D, stream, args
        self.k, self.T = args.k, args.target
        self.rng = np.random.default_rng(args.seed)
        self.M = args.budget * len(D["db"])
        self.acct = None
        if getattr(args, "memory_accounting", "v9") == "bytes":
            if getattr(args, "cache_impl", "python") != "core":
                raise SystemExit("--memory-accounting bytes needs --cache-impl core")
            from simulations.approximate_hits.accounting import Accounting
            native = int(D.get("native_bytes", 4))
            self.acct = Accounting(D["db"].shape[1], native if args.pool_dtype == "native" else 4, native, args.bits,
                                   getattr(args, "core_shell_code", "sq"), args.R, getattr(args, "core_repeat_fast", False),
                                   args.graph_m, args.center_graph_m)
            self.M = self.acct.budget_units(args.budget, len(D["db"]))
        elif getattr(args, "pool_dtype", "float32") != "float32":
            raise SystemExit("--pool-dtype native needs --memory-accounting bytes")
        if getattr(args, "core_seq_build", False):
            # the compaction rebuild builds the graph with 32 threads, whose insert order differs between runs; the core reads this
            # at its first graph build, so set it before the cache is made
            os.environ["CORE_SEQ_BUILD"] = "1"
        if getattr(args, "cache_impl", "python") == "core":     # the C++ core (doc 9ah), .venv-core
            if args.core_ef1 <= 0 and (args.core_ef2 > 0 or args.core_ef2_auto):
                raise SystemExit("--core-ef2 and --core-ef2-auto search the cache graph: set --core-ef1 > 0 "
                                 "(tune_core.py gives it per cell)")
            from simulations.approximate_hits.core_cache import CoreCache
            # 11-26: --no-maintain on the core = silent database changes: the cache is never told about inserts or deletes (apply_events
            # skips data_changed); the truth still changes. (The core cannot hold frozen balls; the cache simply is not notified.)
            self.cache = CoreCache(D, args.k, args.R, args.bits, self.M,
                                   maintain=True, threads=args.core_threads,
                                   ef1=args.core_ef1, ef2=args.core_ef2, ball_mode=args.core_ball_mode,
                                   ball_m=args.core_ball_m, ball_ef=args.core_ball_ef,
                                   ball_scan_below=args.core_ball_scan_below,
                                   repeat_fast=getattr(args, "core_repeat_fast", False),
                                   shell_code=getattr(args, "core_shell_code", "sq"),
                                   pq_dir=getattr(args, "core_pq_dir", None),
                                   insert_ef=getattr(args, "core_insert_ef", 40),
                                   shell_range=getattr(args, "shell_range", "minmax"),
                                   serve_balls=getattr(args, "core_serve_balls", 0),
                                   serve_cert=getattr(args, "core_serve_cert", False),
                                   p_cap=getattr(args, "shell_p_cap", 1.0),
                                   graph_m=getattr(args, "graph_m", 32), center_graph_m=getattr(args, "center_graph_m", 16),
                                   acct=self.acct)
        else:
            self.cache = Cache(D, args.k, args.R, args.bits, self.M,
                               maintain=not getattr(args, "no_maintain", False))
        self.cache.shell_scope = getattr(args, "shell_scope", "all")
        self.cache.shell_scan_frac = getattr(args, "shell_scan_frac", 1.0)
        n_balls = getattr(args, "n_balls", N_BALLS)
        if n_balls != N_BALLS:
            if getattr(args, "cache_impl", "python") != "core":
                raise SystemExit("--n-balls other than 3 needs --cache-impl core")
            self.cache.core.set_n_balls(int(n_balls))
        rule, check = getattr(args, "delete_rule", "oracle"), getattr(args, "insert_check", "linear")
        if (rule != "oracle" or check != "linear") and getattr(args, "cache_impl", "python") != "core":
            raise SystemExit("--delete-rule and --insert-check other than the defaults need --cache-impl core")
        if check == "center-hnsw":
            if rule == "oracle":
                raise SystemExit("--insert-check center-hnsw needs a delete rule other than oracle")
            if args.core_ball_mode == "fit":
                raise SystemExit("--insert-check center-hnsw needs a center graph (--core-ball-mode fit-m)")
        if rule != "oracle" and getattr(args, "no_maintain", False):
            raise SystemExit("--delete-rule needs a maintained cache")
        if rule != "oracle" or check != "linear":
            self.cache.delete_rule, self.cache.insert_check = rule, check
            self.cache.insert_m, self.cache.insert_ef = args.core_ball_m, args.core_ball_ef
        self.cache.shell_balls = getattr(args, "shell_balls", 3)
        self.refit_mode, self.refit_every = parse_refit(getattr(args, "refit", "none"))
        if self.refit_mode != "none" and getattr(args, "timing_compose", None):
            raise SystemExit("--refit needs untimed runs (the features of timed lookups are not kept)")
        self._refit_pending = False
        self.neff = None
        self._ex = None
        self.log = []
        self.cost = {"topk": 0, "topR": 0, "center_checks": 0, "label_updates": 0}
        self.maintained = getattr(args, "cal_labels", "serve") == "maintained"
        self.cal_stale = False
        self.since_refresh = 0      # batches since maintained labels were refreshed
        ev = D.get("events")
        self.ev = ev                # database events (data-change runs) or None
        self.ev_i = 0
        self.events = []
        self.lam = None
        self.timing = None
        if getattr(args, "timing_compose", None):
            if getattr(args, "cache_impl", "python") != "core":
                raise SystemExit("--timing-compose needs --cache-impl core")
            self.timing = {"compose": np.load(args.timing_compose), "every": args.timing_every,
                           "compose_every": getattr(args, "timing_compose_every", 0) or args.timing_every,
                           "lat": [], "hit": [], "stages": [], "dt": []}
        self.reset_detection()
        self.window = []            # (query, served, audited, audit rate), since the last alarm

    def _og_alarm(self, t):
        """doc 9aw: an alarm in continuous greedy. Calibration and patching use only the requests of the recent block (the
        last --drift-queries, the ones the test saw) and later; lambda is held (audit mode: every hit audited for one batch) or
        nothing is served for one batch (hold mode), then lambda is calibrated on the post-alarm labels."""
        a = self.a
        ws = t - a.drift_queries
        self.win_start = ws
        self.cal = [c for c in self.cal if c[0] > ws]
        self.ref = [r for r in self.ref if r[0] > ws]
        self.audits = [r for r in self.audits if r[0] > ws]
        self.n_checks = 0
        if getattr(a, "alarm_mode", "audit") == "hold":
            self.hold_until = t + a.batch
        else:
            self.defer_cal_until = t + a.batch
        if getattr(a, "og_every", 0) and self.ref:
            self.ref_sample = np.concatenate([r[1] for r in self.ref])[-a.drift_queries:]    # post-alarm scores, same cache until the next patch

    def debt_budget_now(self):
        """11-28 (--debt-auto): the budget in force: the noise-scaled one once calibration has measured it (debt_auto_budget), else
        --debt-budget. Without --debt-auto: --debt-budget."""
        B0 = getattr(self.a, "debt_budget", 0.0)
        if B0 <= 0 or not getattr(self.a, "debt_auto", False):
            return B0
        return getattr(self, "debt_B", None) or B0

    def cal_target(self):
        """11-27 debt technique (--debt-budget B > 0): the retention target calibration aims at rises with the measured shortfall
        (debt): T with no debt, --debt-max-aim at the budget, linear in between. Without the technique: T."""
        B = self.debt_budget_now()
        if B <= 0:
            return self.T
        hi = getattr(self.a, "debt_max_aim", 0.99)
        return self.T + (hi - self.T) * min(getattr(self, "debt", 0.0) / B, 1.0)

    def debt_stop(self, t):
        """11-27 debt technique: the measured shortfall reached the budget. The cache serves nothing in the next batch (every query is
        a miss, so every query is labeled), and calibration and repopulation then use only queries from after the stop; the debt
        restarts at zero."""
        self.win_start = t
        self.cal = [c for c in self.cal if c[0] > t]
        self.ref = [r for r in self.ref if r[0] > t]
        self.audits = [r for r in self.audits if r[0] > t]
        self.n_checks = 0
        self.hold_until = t + self.a.batch
        self.debt = 0.0
        self.debt_B = None          # 11-28 --debt-auto: measured again on the labels after the stop
        if self.refit_mode == "after-stop":
            self._refit_pending = True

    def abstain_restart(self, t, abstained):
        """--abstain-restart: the cutoff has been undefined for so long that every label in the calibration window was collected
        while the cache served nothing. The debt only falls on audited hits, so it cannot fall while abstaining; a debt stop
        would restart it, but none can occur. Treat this as a stop for calibration: zero the debt (the aim falls to T and the debt
        budget is measured again) and recalibrate on the window's labels, which are all misses and so unbiased. The cache keeps
        its contents. Returns True when it restarted."""
        if not abstained:
            self._abstain_first = None
            return False
        if getattr(self, "_abstain_first", None) is None:
            self._abstain_first = t
        if self.lam is not None or getattr(self, "debt", 0.0) <= 0.0 or not self.cal:
            return False
        if min(c[0] for c in self.cal) < self._abstain_first:
            return False
        self.events.append({"t": int(t), "event": "abstain_restart", "debt": float(self.debt), "aim": float(self.cal_target())})
        self.debt = 0.0
        self.debt_B = None
        if self.refit_mode == "after-stop":
            self._refit_pending = True
        return True

    def _fingerprint(self, parts):
        """--fingerprint (logging only): short hashes of what a batch served from, to find the first batch where two runs differ."""
        import hashlib

        def h(*arrays):
            m = hashlib.sha1()
            for x in arrays:
                m.update(np.ascontiguousarray(x).tobytes())
            return m.hexdigest()[:12]

        mp = getattr(self.model, "params", None) or {}
        feats = [p_[5] for p_ in parts if p_[5] is not None]
        return {"score": h(np.concatenate([p_[0] for p_ in parts])),
                "feat": h(np.vstack(feats)) if feats else None,
                "near": h(np.concatenate([np.asarray(p_[4]).ravel() for p_ in parts])),
                "model": h(*[np.asarray(mp[k_], dtype=np.float64) for k_ in sorted(mp)]),
                "entries": h(np.array(sorted(self.cache.entries.items()), dtype=np.int64).ravel())}

    def reset_detection(self):
        """Start calibration and the drift tests afresh (after an alarm or a
        rebuild): only labels arriving from now on are used."""
        self.cal = []               # (t, scores, retentions, weights, queries) of labeled queries
        self.ref = []               # (t, scores) of all queries (score / hit-rate tests)
        self.audits = []            # (batch end t, retentions, weights) of audited hits
        self.n_checks = 0

    # -- calibration -------------------------------------------------------

    def y(self, qidx, near):
        """Label of each query: --label served (default since 11-12, doc 9o): share of the
        backend's top-k in the answer the cache would serve; cached: share of it that is cached
        (identical with an exact backend)."""
        if getattr(self.a, "label", "served") == "served":
            return self.cache.served_retention(qidx, near)
        return self.cache.retention(qidx)

    def calibrate(self, t):
        """lambda from the labeled queries of the last --cal-span queries since
        the last reset (weighted normal bound, fixed order)."""
        self._cutoff_diag = None
        fz = getattr(self.a, "freeze_lambda_at", 0)
        if fz < 0:
            fz = self.a.warmup          # -1: no recalibration after the warm-up
        if fz and t > fz and getattr(self, "lam", None) is not None:
            return                      # 11-26 reference: lambda frozen from this request on (no recalibration)
        lo = max(t - self.a.cal_span, getattr(self, "win_start", 0))      # doc 9aw: after an alarm only newer labels
        self.cal = [c for c in self.cal if c[0] > lo]
        self.ref = [r for r in self.ref if r[0] > lo]
        self.audits = [r for r in self.audits if r[0] > lo]
        if not self.cal:
            self.lam = None
            self.neff = None
            if getattr(self.a, "cutoff_diag", False):
                self._cutoff_diag = {"why": "no_labels"}
            return
        self.since_refresh += 1
        if t < getattr(self, "defer_cal_until", -1):      # alarm, audit mode: lambda stays while every hit is audited
            return
        self._maybe_refit(t)
        every = getattr(self.a, "maintain_every", 1)
        if self.maintained and self.cal_stale and (self.since_refresh >= every
                                                   or self.cal_stale == "now"):
            # maintained labels: each stored query's answer is kept current
            # (updated on inserts / deletes), so its score and retention are
            # recomputed against the current cache and database
            qs = np.concatenate([c[4] for c in self.cal])
            sc, X, nq = self.cache.scores(qs, self.model)
            yy = self.y(qs, nq)
            out, i = [], 0
            for c in self.cal:
                n = len(c[4])
                out.append((c[0], sc[i:i + n], yy[i:i + n], c[3], c[4]) + ((X[i:i + n],) if len(c) > 5 else ()))
                i += n
            self.cal = out
            self.cal_stale = False
            self.since_refresh = 0
        s = np.concatenate([c[1] for c in self.cal])
        y = np.concatenate([c[2] for c in self.cal])
        w = np.concatenate([c[3] for c in self.cal])
        diag = {} if getattr(self.a, "cutoff_diag", False) else None
        self.lam = select_weighted(s, y, w, threshold_grid(s), self.cal_target(), self.a.delta,
                                   start=getattr(self, "lam_start", None), min_neff=getattr(self.a, "min_neff", 0.0),
                                   diag=diag) \
            if len(s) >= 2 else None
        self._cutoff_diag = diag if len(s) >= 2 or diag is None else {"why": "lt2_labels"}
        if diag is not None and len(s) >= 2:
            # logging only: would a threshold be selectable at aim = T (the aim is raised by the debt)
            if self.cal_target() > self.T:
                lam_t = select_weighted(s, y, w, threshold_grid(s), self.T, self.a.delta,
                                        start=getattr(self, "lam_start", None), min_neff=getattr(self.a, "min_neff", 0.0))
            else:
                lam_t = self.lam
            diag["lam_at_T"] = None if lam_t is None else float(lam_t)
            diag["pass_at_T"] = lam_t is not None
        if getattr(self.a, "uncalibrated", False) and len(s) >= 2:
            # ablation: serve when the predicted recall is at least T (the logistic model's score is the logit)
            self.lam = float(np.log(self.T / (1 - self.T))) if getattr(self.a, "model", "logistic") == "logistic" else float(self.T)
        self.neff = neff_at(s, w, self.lam) if self.lam is not None else None
        if getattr(self.a, "debt_auto", False) and getattr(self, "debt_B", None) is None and self.lam is not None \
                and getattr(self.a, "debt_budget", 0.0) > 0:
            m_ = s >= self.lam
            if m_.sum() >= 200:
                self.debt_B, info = debt_auto_budget(y[m_], w[m_], self.T, self.a.audit_rate, getattr(self.a, "debt_arl", 3.1e5),
                                                     rule=getattr(self.a, "debt_auto_rule", "cusum"), B0=self.a.debt_budget,
                                                     ref_sd=getattr(self.a, "debt_ref_sd", 0.15))
                self.events.append(dict(info, t=int(t), event="debt_budget", B=float(self.debt_B), n=int(m_.sum())))

    def _cut_to_budget(self, entries):
        """Bytes accounting: the greedy choice counts cached vectors only; keep its first entries (in the order chosen) whose
        vectors and overhead (centers, lists, graphs, estimated from the hnswlib formula) fit in f x M."""
        a, acct = self.a, self.acct
        limit = a.f * self.M
        seen, keep, n_members = set(), {}, 0
        graph = a.core_ef1 > 0
        cgraph = a.core_ball_mode in ("fit-m", "near")
        for c, K in entries.items():
            ball = topk_present(self.D, [c], K)[0]
            new = set(ball.tolist()) - seen
            est = acct.estimate_units(len(seen) + len(new), len(keep) + 1, n_members + len(ball), graph, cgraph)
            if est > limit and keep:
                break
            seen |= new
            n_members += len(ball)
            keep[c] = K
        if len(keep) < len(entries):
            logger.info(f"bytes accounting: kept {len(keep)} of the greedy's {len(entries)} entries within {limit:.0f} pool vectors")
        return keep

    def _maybe_refit(self, t):
        """--refit: refit the model on the calibration window (features and labels as measured at serve time, with the
        labels' weights), rescore the window with it and restart the walk from the strictest threshold (the fit split's
        start belongs to the old model). Exact repeats keep their fast-path score."""
        mode = self.refit_mode
        if mode == "none":
            return
        if mode == "every":
            due = t > self.a.warmup and ((t - self.a.warmup) // self.a.batch) % self.refit_every == 0
        else:
            due = self._refit_pending
        if not due or not all(len(c) > 5 for c in self.cal):
            return
        y = np.concatenate([c[2] for c in self.cal])
        if len(y) < REFIT_MIN_ROWS or float(y.max()) == float(y.min()):
            return
        X = np.vstack([c[5] for c in self.cal])
        w = np.concatenate([c[3] for c in self.cal])
        fast = np.concatenate([c[1] for c in self.cal]) >= 1e8
        self.model = fit_model(self.a.model, X[~fast], y[~fast], w[~fast]) if fast.any() else fit_model(self.a.model, X, y, w)
        out, i = [], 0
        for c in self.cal:
            n = len(c[1])
            s_new = np.where(fast[i:i + n], c[1], self.model(c[5]))
            out.append((c[0], s_new, c[2], c[3], c[4], c[5]))
            i += n
        self.cal = out
        self.lam_start = None
        self._refit_pending = False
        self.events.append({"t": int(t), "event": "refit", "n": int(len(y)), "mode": mode})

    # -- warm-up -----------------------------------------------------------

    def warmup(self):
        a, rng = self.a, self.rng
        w = self.stream[:a.warmup]
        self.cost["topR"] += len(w)
        perm_idx = rng.permutation(len(w))          # same draws as rng.permutation(w)
        perm = np.asarray(w)[perm_idx]
        if getattr(a, "oracle_score", None) is not None:
            # ORACLE probe: greedy scores on stream[START:END] (requests that come later, i.e. it
            # sees the future); candidates = 60% of the warm-up, 20% fit the model, 20% calibrate
            n = len(w) // 5
            cand, fit, cal = perm[:3 * n], perm[3 * n:4 * n], perm[4 * n:]
            score = self.stream[a.oracle_score[0]:a.oracle_score[1]]
        elif getattr(a, "warm_split", None) is None:
            n = len(w) // 5
            cand, score, fit, cal = perm[:n], perm[n:3 * n], perm[3 * n:4 * n], perm[4 * n:]
        else:       # --warm-split: shares of the warm-up for candidates / scoring / model fit / calibration
            cut = [0] + [int(round(x * len(w))) for x in np.cumsum(a.warm_split)]
            cut[-1] = len(w)
            cand, score, fit, cal = (perm[cut[i]:cut[i + 1]] for i in range(4))
        # --og-repop: warm-up positions on the candidate side (the warm-up's candidate split), by stream position
        self.warm_cand_pos = np.sort(perm_idx[:len(cand)])
        entries, score_hits = greedy_entries(self.D, [(int(c), a.R) for c in cand], score,
                                             np.ones(len(score)), a.f * self.M, self.k, self.T)
        if self.acct is not None:
            entries = self._cut_to_budget(entries)
        self.cache.replace(entries)
        self.cache.set_p_to_fill()
        if self.acct is not None:        # the estimate of the graphs can be short: leave out the last entries until the measured memory fits
            while self.cache.memory() > self.M and len(self.cache.entries) > 1:
                self.cache.remove(list(self.cache.entries)[-1])
                self.cache.set_p_to_fill()
        if getattr(a, "core_ef2_auto", 0) and getattr(self.cache, "ef2", 0):
            # 11-30: the serving search list is chosen before any label is computed, so every calibration label describes the
            # answers the cache will actually serve
            self.ef2_max = int(self.cache.ef2)
            self.tune_ef2(np.unique(np.asarray(fit)), a.warmup)
        X, nf = self.cache.features(fit)
        y_fit = self.y(fit, nf)
        self.model = fit_model(getattr(a, "model", "logistic"), X, y_fit)
        # starting threshold of the calibration walk, from the fit split (doc 9p)
        self.fit_q = fit
        self.lam_start = (start_from_fit(self.model(X), y_fit, self.T, a.delta)
                          if getattr(a, "start", "fit") == "fit" else None)
        s, X, nc = self.cache.scores(cal, self.model)
        self.cal = [(a.warmup, s, self.y(cal, nc), np.ones(len(cal)), cal) + ((X,) if self.refit_mode != "none" else ())]
        self.ref = [(a.warmup, s)]
        self.calibrate(a.warmup)
        # in-sample check (11-14): the warm-up cache on the scoring requests greedy optimized for:
        # greedy's oracle hits (any retention-T admission), the cache's oracle hits with the shell
        # sample, and the calibrated policy (model score >= lambda) with its mean retention
        ss, Xs, ns = self.cache.scores(score, self.model)
        ys = self.y(score, ns)
        srv = ss >= self.lam if self.lam is not None else np.zeros(len(score), bool)
        self.insample = {"n_score": int(len(score)), "n_cand": int(len(cand)),
                         "distinct_cand": int(len(np.unique(cand))),
                         "greedy_oracle_hit_rate": float(score_hits / max(len(score), 1)),
                         "cache_oracle_hit_rate": float(oracle_hits(self.cache, score, np.ones(len(score)),
                                                                    self.k, self.T) / max(len(score), 1)),
                         "calibrated_hit_rate": float(srv.mean()),
                         "calibrated_retention": float(ys[srv].mean()) if srv.any() else None,
                         "entries": int(len(entries)), "cached_vectors": int(self.cache.n_cached())}
        logger.info(f"in-sample (scoring split): {self.insample}")
        logger.info(f"warm-up: {len(entries)} entries, {self.cache.n_cached()} cached vectors, "
                    f"p = {self.cache.p:.3f}, memory {self.cache.memory():.0f} / {self.M:.0f}, "
                    f"lambda {self.lam}")
        self.mem_snapshot("warmup_end")

    def mem_snapshot(self, label):
        """--mem-report: process memory next to the bytes charged and the uncharged working state."""
        if not getattr(self.a, "mem_report", None):
            return
        from simulations.approximate_hits import mem_probe
        extra = {"cached_vectors": int(self.cache.n_cached()), "entries": int(len(self.cache.entries)), "budget_units": float(self.M)}
        if self.acct is not None:
            extra.update(charged_bytes={k_: float(v_) for k_, v_ in self.cache.charge_report().items()}, unit_bytes=float(self.acct.unit))
        if getattr(self, "_aux_bytes", None):
            extra["aux_bytes"] = self._aux_bytes
        mem_probe.snapshot(self.a.mem_report, label, **extra)

    # -- warm-up product (shared by timing runs of the same cell, doc 9ad) -------

    EF2_LADDER = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048)

    def tune_ef2(self, qidx, t, apply=True):
        """11-30 automatic serving search list (--core-ef2-auto R): the smallest ef2 on EF2_LADDER (>= k, <= the configured --core-ef2)
        whose stage-2 answers share at least R of their k results with the exact top-k over the cached vectors, averaged over up to
        --core-ef2-auto-n of the given requests. No workload knob: R is a property of the serving search, not of the workload.
        Returns the choice; apply=False leaves cache.ef2 as it is (the caller applies it later)."""
        a, cache = self.a, self.cache
        if not hasattr(self, "rng_ef2"):          # its own random stream: the run's other draws stay as without --core-ef2-auto
            self.rng_ef2 = np.random.default_rng(1_000_003 + int(getattr(a, "seed", 0) or 0))
        qs = np.asarray(qidx)
        if len(qs) > a.core_ef2_auto_n:
            qs = self.rng_ef2.choice(qs, a.core_ef2_auto_n, replace=False)
        if len(qs) == 0 or cache.n_cached() < self.k:
            return None
        import time as _t
        t0 = _t.perf_counter()
        xs = [np.ascontiguousarray(np.asarray(self.D["q"][q], np.float32)) for q in qs]
        exact = [set(np.asarray(cache.core.serve(x, 0)).tolist()) for x in xs]
        top = getattr(self, "ef2_max", int(cache.ef2) or 512)
        ladder = [e for e in self.EF2_LADDER if self.k <= e <= top] or [top]
        if ladder[-1] != top:
            ladder.append(top)
        chosen, ov = ladder[-1], None
        for e in ladder:
            o = float(np.mean([len(set(np.asarray(cache.core.serve(x, e)).tolist()) & ex) / max(1, len(ex)) for x, ex in zip(xs, exact)]))
            if o >= a.core_ef2_auto:
                chosen, ov = e, o
                break
            ov = o
        old = int(cache.ef2)
        if apply:
            cache.ef2 = int(chosen)
        self.events.append({"t": int(t), "event": "ef2_auto", "ef2": int(chosen), "previous": old, "overlap": ov, "n": int(len(qs)),
                            "cached": int(cache.n_cached()), "s": round(_t.perf_counter() - t0, 2)})
        logger.info(f"ef2 auto at {t}: {old} -> {chosen} (overlap {ov:.4f} over {len(qs)} requests, {cache.n_cached()} cached vectors)")
        return int(chosen)

    WARM_KEYS = ("budget", "seed", "warmup", "stream", "target", "delta", "k", "f", "R", "bits", "warm_split",
                 "oracle_score", "backend_file", "backend_target", "shell_scope", "shell_balls", "max_ball_k", "shell_scan_frac", "n_balls",
                 "start", "label", "audit_rate", "cal_span")

    def warm_key(self):
        return {k: getattr(self.a, k, None) for k in self.WARM_KEYS}

    def warm_product(self):
        """Everything warmup() produced, picklable (the scorer as its coefficients)."""
        return dict(key=self.warm_key(), entries=dict(self.cache.entries), params=self.model.params, lam=self.lam,
                    lam_start=getattr(self, "lam_start", None), fit_q=self.fit_q, cal=self.cal, ref=self.ref,
                    insample=self.insample, rng=self.rng.bit_generator.state, cost=dict(self.cost),
                    warm_cand_pos=getattr(self, "warm_cand_pos", None))

    def restore_warm(self, prod):
        """Install a warm_product() instead of running warmup(): the same cache, model, cutoff,
        calibration set and random state, without the greedy selection (minutes at 10%)."""
        if prod["key"] != self.warm_key():
            raise ValueError("warm-up product made with other options")
        if getattr(self.a, "core_ef2_auto", 0):
            raise ValueError("--core-ef2-auto tunes the serving search list inside warmup(): warm-up products are not used")
        self.cache.replace(prod["entries"])
        self.cache.set_p_to_fill()
        mp = prod["params"]
        self.model = (lambda A, mp=mp: ((A - mp["mu"]) / mp["sd"]) @ mp["coef"] + mp["intercept"])
        self.model.params = mp
        self.lam, self.lam_start, self.fit_q = prod["lam"], prod["lam_start"], prod["fit_q"]
        self.cal, self.ref, self.insample = prod["cal"], prod["ref"], prod["insample"]
        self.rng.bit_generator.state = prod["rng"]
        self.cost = prod["cost"]
        if prod.get("warm_cand_pos") is not None:
            self.warm_cand_pos = prod["warm_cand_pos"]

    # -- drift tests -------------------------------------------------------

    def retention_alarm(self, t, level):
        """Audited hits of the last w queries, for each w in SCAN (level split
        over them): normal upper bound on their (weighted) mean retention
        < T. Weights 1 / audit rate; effective n = (sum w)^2 / sum w^2."""
        if not self.audits:
            return False
        ts = np.concatenate([np.full(len(x[1]), x[0]) for x in self.audits])
        ys = np.concatenate([x[1] for x in self.audits])
        ws = np.concatenate([x[2] for x in self.audits])
        z = NormalDist().inv_cdf(1 - level / len(SCAN))
        for w in SCAN:
            m = ts > t - w
            if m.sum() < 30:
                continue
            W = ws[m].sum()
            mu = (ws[m] * ys[m]).sum() / W
            ne = W ** 2 / (ws[m] ** 2).sum()
            sd = np.sqrt((ws[m] * (ys[m] - mu) ** 2).sum() / W * ne / max(ne - 1, 1))
            if mu + z * sd / np.sqrt(ne) < self.T:
                return True
        return False

    def detect(self, t):
        """Run the enabled tests; each at level delta_alarm / (m j (j + 1)) for
        the j-th check since the last reset (m tests; jointly valid), or at
        a fixed per-check level (--alarm-level; false alarms accumulate).
        Returns the name of the first test that fires, or None."""
        a = self.a
        tests = a.detect
        if not tests:
            return None
        self.n_checks += 1
        fixed = getattr(a, "alarm_level", None)
        level = (fixed / len(tests) if fixed else
                 a.delta_alarm / (len(tests) * self.n_checks * (self.n_checks + 1)))
        if "retention" in tests and self.retention_alarm(t, level):
            return "retention"
        allsc = np.concatenate([r[1] for r in self.ref]) if self.ref else np.empty(0)
        recent, base = allsc[-a.drift_queries:], allsc[:-a.drift_queries]
        if getattr(a, "og_every", 0) and getattr(self, "ref_sample", None) is not None:
            if getattr(self, "_patched_at", None) == t:       # the batch was scored by the cache before this patch
                return None
            base = self.ref_sample
        if len(recent) < a.drift_queries or len(base) < a.min_ref:
            return None
        if "score" in tests:
            from scipy.stats import ks_2samp
            if ks_2samp(recent, base).pvalue < level:
                return "score"
        if "hitrate" in tests and self.lam is not None:
            if two_prop_pvalue((recent >= self.lam).sum(), len(recent),
                               (base >= self.lam).sum(), len(base)) < level:
                return "hitrate"
        return None

    # -- rebuild (shadow check) --------------------------------------------

    def _greedy(self, qs, wts):
        """Candidates: the current entries (already cached, free) plus new
        queries (top-R must be fetched). Candidates and scoring queries are
        disjoint (a query's own ball would trivially serve it): a random
        --cand-share of the labeled queries proposes candidates, the rest
        score them (offline used 1 : 4)."""
        perm = self.rng.permutation(len(qs))
        n_c = int(self.a.cand_share * len(qs))
        pool, sc = qs[perm[:n_c]], perm[n_c:]
        new = [int(c) for c in self.rng.choice(pool, min(self.a.c_max, len(pool)), replace=False)
               if int(c) not in self.cache.entries]
        self.cost["topR"] += len(new)
        cand = [(c, self.a.R) for c in new] + list(self.cache.entries.items())
        return greedy_entries(self.D, cand, qs[sc], wts[sc], self.a.f * self.M, self.k,
                              self.T)[0]

    def try_rebuild(self, t):
        """Shadow rebuild on the window (queries since the last alarm).

        A random --cal-share of ALL window queries is held out to calibrate a
        new cache (a cache is never calibrated on its own build data; the
        held-out queries' scores also form the reference of the score tests).
        The labeled rest (misses, weight 1; audited hits, weight 1 / audit
        rate; integer units of 1/10) builds: a proposal from a random half is
        compared with the current cache by oracle hits on the other half and
        a cache built from all of it is installed iff >= (1 + g) better."""
        a = self.a
        if len(self.window) < a.min_window:
            return False
        q = np.array([w[0] for w in self.window], dtype=np.int64)
        srv = np.array([w[1] for w in self.window])
        aud = np.array([w[2] for w in self.window])
        rate = np.array([w[3] for w in self.window])
        lab = np.ones(len(q), bool) if a.oracle_cal else (~srv | aud)
        pi = np.where(srv & (not a.oracle_cal), rate, 1.0)
        hold = self.rng.random(len(q)) < a.cal_share
        b = np.flatnonzero(~hold & lab)
        if len(b) > a.s_max:
            b = self.rng.choice(b, a.s_max, replace=False)
        qs, wts = q[b], np.rint(10 / pi[b]).astype(np.int64)
        half = self.rng.random(len(qs)) < 0.5
        proposal = self._greedy(qs[half], wts[half])
        new_hits = hits_of_entries(self.D, proposal, qs[~half], wts[~half], self.k, self.T)
        cur_hits = oracle_hits(self.cache, qs[~half], wts[~half], self.k, self.T)
        if new_hits < (1 + a.gain) * cur_hits:
            self.events.append({"t": t, "event": "shadow_keep", "new": new_hits, "cur": cur_hits})
            return False
        self.cache.replace(self._greedy(qs, wts))
        self.cache.set_p_to_fill()
        hq = q[hold]
        s, X, nh = self.cache.scores(hq, self.model)
        self.reset_detection()
        hl = lab[hold]
        self.last_hold = (hq, hl, 1 / pi[hold])   # for callers that re-score them (timing harness)
        self.cal = [(t, s[hl], self.y(hq, nh)[hl], 1 / pi[hold][hl], hq[hl])]
        self.ref = [(t, s)]
        self.calibrate(t)
        self.events.append({"t": t, "event": "rebuild", "new": new_hits, "cur": cur_hits,
                            "lambda": self.lam})
        self.cal_stale = "now"
        return True

    # -- LRU ---------------------------------------------------------------

    def lru_update(self, qb, serve, near, t, p_lru):
        """Every miss becomes an entry with K = K_lru (its top-R fetched for
        the shell); least recently used entries are evicted to fit M, in
        chunks sized by the average memory per entry (never more than half
        the entries at once, so the cache cannot be emptied by overshoot)."""
        a, cache = self.a, self.cache
        cache.mark_used(near[serve], t)
        miss = [int(q) for q in qb[~serve] if int(q) not in cache.entries]
        p_adm = getattr(a, "lru_admit_p", 1.0)
        if p_adm < 1.0:            # doc 9aq: admit (and deep-search) only a share of the misses
            if not hasattr(self, "lru_rng"):
                self.lru_rng = np.random.default_rng(a.seed + 11)
            miss = [q for q in miss if self.lru_rng.random() < p_adm]
        self.cost["topR"] += len(miss)
        for q in miss:
            cache.add(q, a.k_lru)
            cache.last_used[q] = t
        cache.p = p_lru
        order = sorted(cache.entries, key=lambda c: cache.last_used.get(c, 0))
        i = 0
        mem = cache.memory()
        while len(cache.entries) > 1 and mem > self.M:
            per = mem / len(cache.entries)
            n_ev = max(1, min(int((mem - self.M) / per), len(cache.entries) // 2))
            for c in order[i:i + n_ev]:
                cache.remove(c)
            i += n_ev
            mem = cache.memory()

    # -- continuous greedy (ogreedy, 11-14) --------------------------------

    def ogreedy_update(self, qb, serve, near, t):
        """Continuous greedy, then (--og-recent-share > 0) the recency segment."""
        fz = getattr(self.a, "og_freeze_after", 0)
        if fz and t > fz:                     # diagnostic: the cache stays as it was at request fz (calibration goes on)
            self.cache.mark_used(near[serve], t)
            lab = self.cal[-1] if (self.cal and self.cal[-1][0] == t) else None
            if lab is not None and len(lab[4]):           # coverage of the frozen cache on this batch (doc 9aw)
                self.cache.prepare()
                cov = oracle_hits(self.cache, np.asarray(lab[4], dtype=np.int64),
                                  np.rint(np.asarray(lab[3]) * 100).astype(np.int64), self.k, self.T) / 100.0 / len(qb)
                self.og_log.append({"t": t, "frozen": True, "realized_prev": cov})
            return
        if getattr(self.a, "og_repop", "exchange") != "exchange":
            self._repop_step(qb, serve, near, t)
        else:
            import time as _t
            _m0, _mc0 = _t.perf_counter(), _t.process_time()
            self._og_diag = (0.0, 0.0)
            self._aux_bytes = None
            before = set(self.cache.entries)
            fetched0, samp0 = getattr(self.cache, "reads", self.cache.vectors_fetched), int(getattr(self.cache, "samp_new", 0))
            self._ogreedy_step(qb, serve, near, t)
            # 11-26: maintenance wall time (repop_s); 11-27: also CPU seconds of the process (repop_cpu_s: immune to SIGSTOP pauses by
            # quiet_tp.sh, counts every BLAS thread), and the share of both spent on the logged-only oracle diagnostic (diag_*), which
            # a real cache would not run: cache work = repop - diag
            self.cost.setdefault("maint", []).append({"t": int(t), "repop_s": _t.perf_counter() - _m0,
                                                      "repop_cpu_s": _t.process_time() - _mc0,
                                                      "diag_s": self._og_diag[0], "diag_cpu_s": self._og_diag[1]})
            now = set(self.cache.entries)
            self._ex = {"ex_added": len(now - before), "ex_evicted": len(before - now),
                        "ex_vectors_read": int(getattr(self.cache, "reads", self.cache.vectors_fetched) - fetched0),
                        "ex_samples_read": int(getattr(self.cache, "samp_new", 0) - samp0),
                        "ex_wall_s": self.cost["maint"][-1]["repop_s"] - self._og_diag[0], "aux_bytes": self._aux_bytes}
            if self.acct is not None:
                self._ex["charged_bytes"] = {k_: float(v_) for k_, v_ in self.cache.charge_report().items()}
            if getattr(self.cache, "index_builds", 0):
                self._ex["shell_index"] = dict(self.cache.core.shell_index_stats(), builds=self.cache.index_builds,
                                               build_s=self.cache.index_s)
        if getattr(self.a, "og_recent_share", 0.0) > 0:
            self._recent_step(qb, serve, t)

    def _recent_step(self, qb, serve, t):
        """Recency segment (doc 9ar): every miss not already an entry becomes a shallow entry, its ordinary top-k
        answer as a K = k ball with no shell. No deep search: the backend read these k vectors for the miss
        anyway (DiskANN reranks with full vectors). Least recently used shallow entries leave when the segment
        holds more than --og-recent-share x M / k entries, or while the cache is over M. Continuous greedy
        neither evicts nor grows shallow entries (growing one would need its deep list)."""
        a, cache, k = self.a, self.cache, self.k
        miss = [int(q) for q in np.unique(qb[~serve]) if int(q) not in cache.entries]
        for q in miss:
            cache.add(q, k, shallow=True)
            cache.last_used[q] = t
        self.cost["recent_adds"] = self.cost.get("recent_adds", 0) + len(miss)
        cap = int(a.og_recent_share * self.M / k)
        order = sorted(cache.shallow, key=lambda c: cache.last_used.get(c, 0))
        n_ev, i = len(order) - cap, 0
        for c in order[:max(n_ev, 0)]:
            cache.remove(c)
        i = max(n_ev, 0)
        mem = cache.memory()
        while mem > self.M and i < len(order):
            ch = order[i:i + 64]
            for c in ch:
                cache.remove(c)
            i += len(ch)
            mem = cache.memory()
        self.cost["recent_evicts"] = self.cost.get("recent_evicts", 0) + i

    def _aux_memory(self, new, sq):
        """Memory held outside the cache budget by continuous greedy's population state at this batch (doc 9as),
        in vector equivalents (bytes / (4 x dim)): the candidates' deep lists as ids (R ids each, 4 bytes) and, if a
        system kept them until the decision, the candidates' deep-list vectors not already cached; the scoring
        set (past misses' top-k ids, 4 bytes each, plus a count); the calibration labels (time, score, label,
        weight: 16 bytes each); the per-entry credits (12 bytes each)."""
        a, cache, k = self.a, self.cache, self.k
        vb = 4.0 * self.D["db"].shape[1]
        R = a.R
        n_c = len(new)
        cand_vec = 0
        if n_c:
            rows = np.asarray(self.D["rank"][np.asarray(new, dtype=np.int64)])[:, :R].ravel()
            rows = np.unique(rows[rows >= 0])
            cand_vec = int((~cache.cached[rows]).sum()) if len(rows) else 0
        n_cal = sum(len(c[1]) for c in self.cal)
        n_cred = sum(len(cr) for _, cr in getattr(self, "og_credit", []))
        pb = self.acct.pool_bytes if self.acct is not None else 4
        by = {"cand_ids": n_c * R * 4, "cand_vectors": cand_vec * self.D["db"].shape[1] * pb, "scoring_set": len(sq) * (k + 1) * 4,
              "cal_labels": n_cal * 16, "credits": n_cred * 12}
        self._aux_bytes = dict(by, total=sum(by.values()))
        return {"cand": n_c, "cand_ids_vec": n_c * R * 4 / vb, "cand_vectors": cand_vec,
                "score_q": int(len(sq)), "score_ids_vec": len(sq) * (k + 1) * 4 / vb,
                "cal_vec": n_cal * 16 / vb, "credit_vec": n_cred * 12 / vb, "budget_vec": float(self.M)}

    def _mini_admit(self, q):
        """Mini cache (doc 9as): store q's backend answer, evicting the least recently used entry when full."""
        self.mini[q] = True
        self.mini.move_to_end(q)
        if len(self.mini) > self.mini_cap:
            self.mini.popitem(last=False)

    def _shallow_only_vectors(self):
        """Cached vectors held by shallow (recency-segment) entries and by no other entry."""
        cache = self.cache
        if not cache.shallow:
            return 0
        sh = np.unique(np.concatenate([cache.members(c) for c in cache.shallow]))
        deep = [cache.members(c) for c in cache.entries if c not in cache.shallow]
        if deep:
            sh = sh[~np.isin(sh, np.concatenate(deep))]
        return int(len(sh))

    def _exchange_marginal(self, pop, pairs, tops, row, cache, cap, phiv, newset):
        """Exchange loop of the unified scoring: candidates and incumbents are valued by the same measure on the same
        scoring queries, both against the CURRENT cache state, recomputed after every change.
          candidate  marginal gain = oracle hits gained by adding its uncached vectors, per new vector
          incumbent  marginal loss = oracle hits lost by removing the vectors only it holds, per freed vector
        Each round: the best candidate by gain per vector; while it does not fit, the incumbent with the smallest loss per
        vector (every incumbent's loss recomputed against the current state, all at once) leaves, but only while that loss
        is below the candidate's gain per vector; its vectors leave the evaluator. Then the candidate is added (the
        evaluator caches its vectors). Entries added or grown in this batch are not victims. Budget: cached vectors <= cap."""
        cache._update_members()
        cnt = cache._count.copy()                    # entries holding each vector
        inc = [c for c in cache.entries if c not in cache.shallow]
        idx = {c: i for i, c in enumerate(inc)}
        mem = [np.asarray(cache.members(c), dtype=np.int64) for c in inc]
        mem_vec = np.concatenate(mem) if mem else np.empty(0, dtype=np.int64)
        mem_own = np.repeat(np.arange(len(inc)), [len(m) for m in mem]) if mem else np.empty(0, dtype=np.int64)
        elig = np.ones(len(inc), dtype=bool)
        victims, chosen, diag0 = [], [], None
        tieb = bool(getattr(self.a, "og_evict_tiebreak", False))
        if tieb:      # per cached vector: total weight of the scoring requests whose top-k holds it
            sp = pop.score.ptr
            vw = np.bincount(np.repeat(np.arange(len(sp) - 1), np.diff(sp)), weights=pop.score.weights[pop.score.query_of],
                             minlength=len(sp) - 1)
        while True:
            alive = (pop.new_vectors > 0)
            if not alive.any():
                break
            d_hits, _, _ = pop._evaluate_candidates(alive)
            if diag0 is None:
                pos = np.flatnonzero(alive & (d_hits > 0))
                diag0 = {"cand_pairs": int(alive.sum()), "pairs_with_gain": int(len(pos)), "new_misses": len(newset),
                         "new_misses_with_gain": len({pairs[j][0] for j in pos if pairs[j][0] in newset})}
            ratio = np.where(alive, phiv * d_hits / np.maximum(pop.new_vectors, 1), -1.0)
            j = int(np.argmax(ratio))
            if ratio[j] <= 0:
                break
            stop = False
            while pop.cache_size + int(pop.new_vectors[j]) > cap:
                ex = (cnt[mem_vec] == 1) & elig[mem_own]
                own = np.bincount(mem_own[ex], minlength=len(inc))
                loss = pop.losses_if_removed(mem_vec[ex], mem_own[ex], len(inc))
                per = np.where(elig & (own > 0), loss / np.maximum(own, 1), np.inf)
                i = int(np.argmin(per)) if len(per) else -1
                if tieb and i >= 0 and np.isfinite(per[i]):
                    # tie-break (doc 9aw), the add side's secondary key on the evict side: among the incumbents with the
                    # least hit loss per freed vector, the one whose freed vectors cover the fewest scoring requests' top-k
                    # (weighted), per freed vector
                    kl = np.bincount(mem_own[ex], weights=vw[mem_vec[ex]], minlength=len(inc)) / np.maximum(own, 1)
                    tied = np.flatnonzero(per == per[i])
                    i = int(tied[np.argmin(kl[tied])])
                if i < 0 or not np.isfinite(per[i]) or per[i] >= ratio[j]:
                    stop = True
                    break
                if getattr(self, "_evs", None) is not None:
                    self._evs.append(("e", int(inc[i]), int(cache.entries.get(inc[i], 0)), float(loss[i]), int(own[i])))
                pop._uncache_vectors(mem_vec[ex & (mem_own == i)])
                cnt[mem[i]] -= 1
                elig[i] = False
                victims.append(inc[i])
            if stop:
                break
            h0_ = pop.score_hits
            res = pop.step(cap)
            if res is None:
                break
            c_sel, K_sel = pairs[res["candidate"]]
            if getattr(self, "_evs", None) is not None:
                self._evs.append(("a", int(c_sel), int(K_sel), float(res["score_hits"] - h0_), int(res["added_vectors"])))
            vecs = tops[row[c_sel], :K_sel]
            cur = cache.members(c_sel) if c_sel in cache.entries else np.empty(0, dtype=np.int64)
            cnt[np.setdiff1d(vecs, cur)] += 1
            chosen.append(c_sel)
            if c_sel in idx:
                elig[idx[c_sel]] = False             # grown this batch: not a victim
        return victims, chosen, diag0 or {}

    # -- periodic repopulation (--og-repop rebuild | patch, doc 9aw) -----------------------------------------------------

    def _repop_record(self, t, n_req):
        """Append this batch to the repopulation history. Each request is assigned once, at random, to the candidate side
        (probability --cand-share) or the scoring side. Candidate side: its labeled requests (misses; audited hits) are
        candidate centers (their deep lists are fetched). Scoring side: labeled requests with weight 1 (miss) or 1 / audit
        rate (audited hit); unaudited hits count as requests with weight 0 (only their number is kept)."""
        a = self.a
        if not hasattr(self, "rp_hist"):
            self.rp_rng = np.random.default_rng(a.seed + 13)
            self.rp_hist = []
            w = np.asarray(self.stream[:a.warmup], dtype=np.int64)
            cpos = getattr(self, "warm_cand_pos", None)
            side = np.zeros(len(w), bool)
            if cpos is not None:
                side[cpos] = True
            else:
                side = self.rp_rng.random(len(w)) < (getattr(a, "og_cand_share", None) or a.cand_share)
            for s0 in range(0, len(w), a.batch):      # warm-up: every request labeled (weight 1), in batch-sized records
                sl = slice(s0, min(s0 + a.batch, len(w)))
                ws, ss = w[sl], side[sl]
                self.rp_hist.append({"t": sl.stop, "cand": ws[ss], "sq": ws[~ss],
                                     "sw": np.ones(int((~ss).sum())), "n_s": int((~ss).sum())})
        lab = self.cal[-1] if (self.cal and self.cal[-1][0] == t) else None
        q = np.asarray(lab[4], dtype=np.int64) if lab is not None else np.empty(0, np.int64)
        wt = np.asarray(lab[3], dtype=float) if lab is not None else np.empty(0)
        cshare = getattr(a, "og_cand_share", None) or a.cand_share
        side = self.rp_rng.random(len(q)) < cshare
        n_unl = max(n_req - len(q), 0)
        n_unl_s = int(self.rp_rng.binomial(n_unl, 1.0 - cshare)) if n_unl else 0
        rec = {"t": t, "cand": q[side], "sq": q[~side], "sw": wt[~side], "n_s": int((~side).sum()) + n_unl_s}
        if getattr(a, "og_score_src", "window") == "window-exact" and getattr(self, "_bt", None) is not None:
            # diagnostic (doc 9aw): every request of the batch on the scoring side with its exact label, weight 1 (the
            # unaudited hits drawn from a separate generator, so the labeled split is the normal run's)
            if not hasattr(self, "rp_rng_u"):
                self.rp_rng_u = np.random.default_rng(a.seed + 17)
            qb_, sv_, au_, _ = self._bt
            unl = qb_[sv_ & ~au_]
            us = self.rp_rng_u.random(len(unl)) >= cshare
            rec["sq_x"] = np.r_[q[~side], unl[us]].astype(np.int64)
        self.rp_hist.append(rec)
        self.cost["topR"] += int(side.sum())

    def _repop_window(self):
        """Smallest window (whole batches back from the newest) whose scoring side estimates the CURRENT cache's oracle hit
        rate p within +- eps at confidence 1 - delta, under the normal approximation to the mean of Y = w Z (Z: oracle hit
        of the request under the hits-only mean-retention rule; w its inverse-probability weight; unaudited hits Y = 0):
        z_(1-delta/2) sqrt(V / n) <= eps. All history (since the start) if no window qualifies.
        Returns (number of records, diagnostics)."""
        a, cache, k = self.a, self.cache, self.k
        H = self.rp_hist[::-1]
        L = k + 1
        D = db_view(self.D)
        hw = np.zeros((len(H), L))
        hw2 = np.zeros((len(H), L))
        ns = np.array([h["n_s"] for h in H], dtype=float)
        cache.prepare()
        for i, h in enumerate(H):
            if len(h["sq"]):
                cnt = cache.cached[topk_present(D, h["sq"], k, key="answer")].sum(axis=1)
                hw[i] = np.bincount(cnt, weights=h["sw"], minlength=L)
                hw2[i] = np.bincount(cnt, weights=h["sw"] ** 2, minlength=L)
        Cw, Cw2, Cn = np.cumsum(hw, 0), np.cumsum(hw2, 0), np.cumsum(ns)
        SC = 100.0                                       # integer units for hits_from_histograms (weights may be fractional)
        hits = hits_from_histograms(np.rint(Cw * SC).astype(np.int64), self.T, k)[0] / SC
        above = np.cumsum(Cw[:, ::-1], 1)[:, ::-1] - Cw   # weight in buckets above b
        adm = np.clip(hits[:, None] - above, 0, Cw)
        frac = np.where(Cw > 0, adm / np.maximum(Cw, 1e-12), 0.0)
        n = np.maximum(Cn, 1)
        mu = adm.sum(1) / n
        m2 = (frac * Cw2).sum(1) / n
        var = np.maximum(m2 - mu ** 2, 0) * n / np.maximum(n - 1, 1)
        z = NormalDist().inv_cdf(1 - a.delta / 2)
        half = z * np.sqrt(var / n)
        ok = np.flatnonzero((half <= a.og_eps) & (Cn > 1))
        j = int(ok[0]) if len(ok) else len(H) - 1
        return j + 1, {"n_scoring": int(Cn[j]), "p_hat": float(mu[j]), "var": float(var[j]), "half": float(half[j]),
                       "qualified": bool(len(ok))}

    def _nrec_for(self, n_req, t):
        """Records (whole batches, newest first) covering the last n_req requests (all history if n_req >= t)."""
        ts = np.array([0] + [h["t"] for h in self.rp_hist])
        if n_req >= t:
            return len(self.rp_hist)
        return int(min(len(self.rp_hist), max(1, int(np.sum(ts[:-1] >= t - n_req)))))

    def _val_Y(self, cnt, w):
        """Per-request Y = w Z on a validation set: Z = the request's share of the hits-only oracle admission (the
        retention-T cutoff computed on the set itself; the partial bucket admitted fractionally)."""
        k, L = self.k, self.k + 1
        Hw = np.bincount(cnt, weights=w, minlength=L)
        hits = hits_from_histograms(np.rint(Hw * 100).astype(np.int64)[None, :], self.T, k)[0][0] / 100.0
        above = np.cumsum(Hw[::-1])[::-1] - Hw
        adm = np.clip(hits - above, 0, Hw)
        frac = np.where(Hw > 0, adm / np.maximum(Hw, 1e-12), 0.0)
        return w * frac[cnt]

    def _repop_select(self, mode, cand_recs, score_recs, cap):
        """One selection (no change to the cache): candidates from cand_recs' candidate side plus the current entries,
        scored on score_recs' scoring side. rebuild: greedy from empty; patch: exchange from the current cache."""
        a, cache, k = self.a, self.cache, self.k
        D = db_view(self.D)
        sq_all = np.concatenate([h["sq"] for h in score_recs]) if score_recs else np.empty(0, np.int64)
        sw_all = np.concatenate([h["sw"] for h in score_recs]) if score_recs else np.empty(0)
        n_s = sum(h["n_s"] for h in score_recs)
        cand_q = np.unique(np.concatenate([h["cand"] for h in cand_recs])).astype(np.int64) if cand_recs \
            else np.empty(0, np.int64)
        kvals = tuple(K for K in K_VALUES if K <= (K_LIMIT[0] or max(K_VALUES)))
        inc = {c: K0 for c, K0 in cache.entries.items() if c not in cache.shallow}
        new = [int(c) for c in cand_q if int(c) not in inc]
        if mode == "rebuild":
            pairs = [(c, K) for c in new for K in kvals] + [(c, K) for c in inc for K in kvals]
        else:
            pairs = [(c, K) for c in new for K in kvals] + [(c, K) for c, K0 in inc.items() for K in kvals if K > K0]
        if not len(sq_all) or not pairs:
            return None
        sq, inv_ = np.unique(sq_all.astype(np.int64), return_inverse=True)
        sw = np.maximum(np.rint(np.bincount(inv_, weights=sw_all)), 0).astype(np.int64)
        cs = np.array(sorted({c for c, _ in pairs}), dtype=np.int64)
        tops = topk_present(D, cs, max(kvals))
        row = {int(c): i for i, c in enumerate(cs)}
        pop = GreedyPopulator([tops[row[c], :K] for c, K in pairs], topk_present(D, sq, k, key="answer"),
                              cache.n_db, k, self.T, score_weights=sw)
        sel, order, victims, chosen = {}, [], [], []
        if mode == "rebuild":
            while pop.step(cap) is not None:
                pass
            for jj in pop.selected:
                c, K = pairs[jj]
                if c not in sel:
                    order.append(c)
                sel[c] = max(sel.get(c, 0), K)
        else:
            cache.prepare()
            pop._cache_vectors(np.asarray(cache.cached_ids, dtype=np.int64))
            victims, chosen, _ = self._exchange_marginal(pop, pairs, tops, row, cache, cap, np.ones(len(pairs)), set(new))
        return {"pop": pop, "pairs": pairs, "new": new, "sel": sel, "order": order, "victims": victims,
                "chosen": chosen, "n_s": n_s, "n_cand": len(cand_q), "n_sq": int(len(sq_all)), "sq": sq, "sw": sw}

    def _repop_grow(self, mode, nv, cap):
        """--og-size grow (doc 9aw): size the selection window by validated improvement.
          validation  the newest nv records (nv from the confidence rule: their scoring side estimates a cache's oracle
                      hit rate within +- eps), held out from scoring;
          trials      selection windows of m = nv, 2 nv, 4 nv, ... older records (and all of them last): candidates from
                      the candidate side of validation + window, scoring on the window's scoring side;
          stop        at the first doubling whose cache does not beat the previous one on validation with significance:
                      paired differences d_i = Y_i(new) - Y_i(old) over the validation requests, one-sided normal lower
                      bound mean(d) - z_(1-delta) sd(d) / sqrt(n) <= 0.
        Returns (records in the window: validation + chosen m, diagnostics). Old data that no longer helps (drift) stops
        the growth by the same test."""
        a, k = self.a, self.k
        H = self.rp_hist
        nv = int(min(nv, len(H) - 1))
        if nv < 1:
            return len(H), {"grow_val_records": 0, "grow_tried": [], "grow_chosen": len(H)}
        val, old = H[-nv:], H[:-nv]
        D = db_view(self.D)
        vq = np.concatenate([h["sq"] for h in val]).astype(np.int64)
        vw = np.concatenate([h["sw"] for h in val])
        n_val = max(sum(h["n_s"] for h in val), 1)
        vtop = topk_present(D, vq, k, key="answer") if len(vq) else None
        sizes, m = [], nv
        while m < len(old):
            sizes.append(m)
            m *= 2
        sizes.append(len(old))
        z1 = NormalDist().inv_cdf(1 - a.delta)
        prevY, best, tried = None, sizes[0], []
        for m in sizes:
            R_ = self._repop_select(mode, val + old[-m:], old[-m:], cap)
            if R_ is None or vtop is None:
                break
            Y = self._val_Y(R_["pop"].cached[vtop].sum(axis=1), vw)
            ent = {"m": int(m), "val_rate": float(Y.sum() / n_val)}
            if prevY is not None:
                d = Y - prevY
                md = d.sum() / n_val
                vd = max((d ** 2).sum() / n_val - md ** 2, 0.0) * n_val / max(n_val - 1, 1)
                lb = md - z1 * np.sqrt(vd / n_val)
                ent.update(diff=float(md), lb=float(lb))
                tried.append(ent)
                if lb <= 0:
                    break
                best = m
            else:
                tried.append(ent)
            prevY = Y
        return nv + best, {"grow_val_records": nv, "grow_tried": tried, "grow_chosen": nv + best}

    def _repop_step(self, qb, serve, near, t):
        """Periodic repopulation after each batch, the warm-up's procedure on a recent window (doc 9aw):
          window       the fewest recent batches whose scoring side meets the confidence rule (_repop_window);
          candidates   the window's candidate-side labeled requests as entries at every K, plus the current entries
                       (rebuild: at every K; patch: grown to larger K);
          scoring      the window's scoring-side labeled requests (weight 1 / labeling probability), disjoint from the
                       candidates by construction (an entry's own request never scores it; repeats of its query do);
          rebuild      budgeted cost-benefit greedy from an EMPTY cache; the selected set replaces the cache (entries
                       already cached keep their vectors);
          patch        from the current cache: the marginal gain / loss exchange (_exchange_marginal).
        Logs selection time, apply time, churn and predicted / realized oracle hit rates."""
        import time as _t
        a, cache, k = self.a, self.cache, self.k
        mode = a.og_repop
        D = db_view(self.D)
        cache.mark_used(near[serve], t)
        cache.prepare()
        # realized: this batch was served by the cache selected at the previous repopulation (never used to select it)
        lab = self.cal[-1] if (self.cal and self.cal[-1][0] == t) else None
        realized = None
        if lab is not None and len(lab[4]):
            realized = oracle_hits(cache, np.asarray(lab[4], dtype=np.int64),
                                   np.rint(np.asarray(lab[3]) * 100).astype(np.int64), k, self.T) / 100.0 / len(qb)
        self._repop_record(t, len(qb))
        t0 = _t.perf_counter()
        n_c = max(cache.n_cached(), 1)
        per = max(cache.memory() / n_c, 1.0 / a.f)      # 11-26: the shell sample keeps its reserve: balls take at most f of the budget
        limit = self.M * (1 - getattr(a, "mini_cache_share", 0.0))
        cap = int(limit / per)
        H = self.rp_hist
        self.rp_count = getattr(self, "rp_count", -1) + 1
        size = getattr(a, "og_size", "fixed")
        cw = getattr(a, "og_cand_window", 0)     # diagnostic: candidate window apart from the scoring window
        nrule, wdiag = self._repop_window() if (size != "fixed" or cw < 0) else (None, {})
        fixed = getattr(a, "og_window", 0)
        grow_diag = None
        if size == "fixed" or (fixed and size == "rule"):   # fixed window: the last og_window requests (whole batches)
            nrec = self._nrec_for(fixed if fixed else a.cal_span, t)
        elif size == "grow":
            if not hasattr(self, "rp_grow_n") or self.rp_count % max(a.og_resize_every, 1) == 0:
                self.rp_grow_n, grow_diag = self._repop_grow(mode, nrule, cap)
            nrec = min(self.rp_grow_n, len(H))
        else:
            nrec = nrule
        ncrec = nrec if cw == 0 else (nrule if cw < 0 else self._nrec_for(cw, t))
        start = H[-nrec - 1]["t"] if len(H) > nrec else 0
        cstart = H[-ncrec - 1]["t"] if len(H) > ncrec else 0
        rec = {"t": t, "mode": mode, "window_batches": nrec, "window_requests": int(t - start), **wdiag,
               "cand_window_requests": int(t - cstart), "realized_prev": realized}
        if grow_diag is not None:
            rec.update(grow_diag)
        src = getattr(a, "og_score_src", "window")
        score_recs = H[-nrec:]
        if src == "window-exact":
            score_recs = [{"sq": h.get("sq_x", h["sq"]), "sw": np.ones(len(h.get("sq_x", h["sq"]))),
                           "n_s": len(h.get("sq_x", h["sq"]))} for h in score_recs]
        elif src == "fresh":
            # diagnostic (doc 9aw): an independent exact sample of the same distribution: requests G..G+W after this batch
            # (never the ones served in the next G requests), weight 1
            G, Wf = int(getattr(a, "og_fresh_gap", 10000)), int(getattr(a, "og_fresh_w", 10000))
            fq = np.asarray(self.stream[t + G:t + G + Wf], dtype=np.int64)
            if len(fq) < Wf // 2:
                fq = np.asarray(self.stream[max(0, t - 20000):t], dtype=np.int64)
            score_recs = [{"sq": fq, "sw": np.ones(len(fq)), "n_s": len(fq)}]
        self._evs = []
        R_ = self._repop_select(mode, H[-ncrec:], score_recs, cap)
        if R_ is None:
            self.og_log.append(rec)
            return
        pop, pairs = R_["pop"], R_["pairs"]
        sel, order, victims, chosen, n_s = R_["sel"], R_["order"], R_["victims"], R_["chosen"], R_["n_s"]
        rec.update({"n_cand_queries": R_["n_cand"], "n_new_cand": len(R_["new"]), "n_pairs": len(pairs),
                    "n_scoring_labeled": R_["n_sq"]})
        before_e = dict(cache.entries)
        before_v = np.asarray(cache.cached_ids, dtype=np.int64).copy()
        predicted = pop.score_hits / max(n_s, 1)
        if getattr(a, "og_dump", None):       # doc 9aw diagnostics: cache before, ordered exchange events, scoring set
            Path(a.og_dump).mkdir(parents=True, exist_ok=True)
            ev = self._evs or [("x", -1, 0, 0.0, 0)]
            np.savez(Path(a.og_dump) / f"b{t}.npz", t=t, ent_c=np.array(list(before_e), np.int64),
                     ent_k=np.array(list(before_e.values()), np.int64), ev_type=np.array([e[0] for e in ev]),
                     ev_c=np.array([e[1] for e in ev], np.int64), ev_k=np.array([e[2] for e in ev], np.int64),
                     ev_val=np.array([e[3] for e in ev]), ev_vec=np.array([e[4] for e in ev], np.int64),
                     sq=np.asarray(R_["sq"], np.int64), sw=np.asarray(R_["sw"], np.int64), n_s=n_s, lam=self.lam)
        self._evs = None
        t1 = _t.perf_counter()
        if mode == "rebuild":
            cache.replace(sel)
            for c in sel:
                if before_e.get(c) != sel[c]:
                    cache.last_used[c] = t
            trim = order[::-1]
        else:
            for v in victims:
                if v in cache.entries:
                    cache.remove(v)
            for jj in pop.selected:
                c, K = pairs[jj]
                if cache.entries.get(c, 0) < K:
                    cache.add(c, K)
                    cache.last_used[c] = t
            trim = sorted((c for c in cache.entries if c not in chosen), key=lambda c: cache.last_used.get(c, 0)) + chosen[::-1]
        mem, n_trim = cache.memory(), 0
        if mem > limit:     # shell growth: trim the last chosen first
            for v in trim:
                if mem <= limit or len(cache.entries) <= 1:
                    break
                if v in cache.entries:
                    cache.remove(v)
                    n_trim += 1
                    mem = cache.memory()
        cache.prepare()
        t2 = _t.perf_counter()
        after_v = np.asarray(cache.cached_ids, dtype=np.int64)
        after_e = dict(cache.entries)
        v_in = int((~np.isin(after_v, before_v)).sum())
        v_out = int((~np.isin(before_v, after_v)).sum())
        inter_v = len(after_v) - v_in
        pe_b, pe_a = set(before_e.items()), set(after_e.items())
        rec.update({"select_s": t1 - t0, "apply_s": t2 - t1, "predicted": predicted, "cap": cap,
                    "added_ids": [int(c) for c in after_e if c not in before_e],
                    "removed_ids": [int(c) for c in before_e if c not in after_e],
                    "added": sum(c not in before_e for c in after_e), "removed": sum(c not in after_e for c in before_e),
                    "resized": sum(c in before_e and before_e[c] != K for c, K in after_e.items()), "trimmed": n_trim,
                    "vec_in": v_in, "vec_out": v_out,
                    "jaccard_entries": len(pe_b & pe_a) / max(len(pe_b | pe_a), 1),
                    "jaccard_vectors": inter_v / max(len(after_v) + len(before_v) - inter_v, 1),
                    "entries": len(after_e), "cached": int(len(after_v)), "memory": float(mem)})
        self.og_log.append(rec)

    def _credit_prop(self, rows):
        """doc 9aw: per-hit proportional credit. Each served hit carries credit (its answer vectors held by some entry) / k, divided
        among the entries holding any of its answer vectors in proportion to how many of those vectors each holds."""
        H, k, cred = self.cache._holders, self.k, {}
        for row in np.asarray(rows):
            cnt, covered = {}, 0
            for v in row.tolist():
                h = H.get(v)
                if h:
                    covered += 1
                    for c in h:
                        cnt[c] = cnt.get(c, 0) + 1
            tot = sum(cnt.values())
            for c, n in cnt.items():
                cred[c] = cred.get(c, 0.0) + (covered / k) * n / tot
        return cred

    def _ogreedy_step(self, qb, serve, near, t):
        """Continuous utility-driven maintenance (doc 9ac). After each batch:
          scoring set   the misses of the last --og-span requests BEFORE this batch (fully
                        labeled: the backend answered them; no audited-hit up-weighting), with
                        multiplicities; this batch's misses are the candidates, so scoring them on
                        themselves would make every miss serve itself (a first version did: ~90% of
                        the entries replaced every batch);
          candidates    this batch's misses as new entries at every K of K_VALUES, and every
                        current entry grown to each larger K;
          credits       per entry: served answer vectors it supplied over the last --og-span
                        requests / k (hits attributable to it);
          exchange      greedy picks the candidate with the most marginal scoring hits per new
                        vector (the offline greedy's rule, starting from the current cache);
                        when it does not fit, victims are evicted, in order of credit per vector
                        (--og-evict utility; only while the victim's credit per vector is below the
                        candidate's gain per vector) or least recently used first (--og-evict lru;
                        whenever room is needed). Entries added this batch are not victims.
        The populator still counts victims' vectors as cached within the batch (a slightly
        optimistic gain for candidates sharing them); the next batch scores the real cache."""
        a, cache, k = self.a, self.cache, self.k
        span = a.og_span or a.cal_span
        # oracle hit rate of the cache in force during this batch, on the batch's labeled requests (misses weight 1, audited
        # hits 1 / rate): what the cache could answer at the target, whether or not the hit model serves it (logged, doc 9aw)
        realized = None
        import time as _t
        _d0, _dc0 = _t.perf_counter(), _t.process_time()      # 11-27: this diagnostic is not cache work; its time is logged apart
        _lab = self.cal[-1] if (self.cal and self.cal[-1][0] == t) else None
        if _lab is not None and len(_lab[4]):
            cache.prepare()
            realized = oracle_hits(cache, np.asarray(_lab[4], dtype=np.int64),
                                   np.rint(np.asarray(_lab[3]) * 100).astype(np.int64), k, self.T) / 100.0 / len(qb)
        self._og_realized = realized
        self._og_diag = (_t.perf_counter() - _d0, _t.process_time() - _dc0)
        if not getattr(self, "og_seeded", False):
            # seed both windows with the warm-up requests (all labeled), served by the warm-up cache
            # and cutoff: otherwise the first batches would see ~1,000 requests of credit and evict
            # most warm-up entries as "unused" (a first version evicted 582 of 826 in batch one)
            self.og_seeded = True
            w = np.asarray(self.stream[:a.warmup], dtype=np.int64)
            sw0, Xw, nw = cache.scores(w, self.model)
            sw_ = (sw0 >= self.lam) if self.lam is not None else np.zeros(len(w), bool)
            hv0 = np.bincount(np.asarray(nw[sw_]).ravel(), minlength=cache.n_db) if sw_.any() else None
            cred0 = {}
            if hv0 is not None and getattr(a, "og_credit_mode", "full") == "prop":
                cred0 = self._credit_prop(np.asarray(nw[sw_]))
            elif hv0 is not None:
                cache._update_members()
                if getattr(a, "og_credit_mode", "full") == "split":      # a served vector's credit is shared by the entries holding it
                    hv0 = hv0 / np.maximum(cache._count, 1)
                for c in cache.entries:
                    v = hv0[cache.members(c)].sum()
                    if v:
                        cred0[c] = v / k
            self.og_credit = [(a.warmup, cred0)]
            wm = w[~sw_]
            self.og_miss = [(a.warmup, wm[og_build_half(wm)] if a.og_split else wm)]
        own = serve & ~getattr(self, "_tmask", np.zeros(len(serve), bool))[:len(serve)] \
            if len(getattr(self, "_tmask", ())) == len(serve) else serve
        cache.mark_used(near[own], t)
        # credits of this batch
        hv = np.bincount(np.asarray(near[own]).ravel(), minlength=cache.n_db) if own.any() else None
        cred = {}
        if hv is not None and getattr(a, "og_credit_mode", "full") == "prop":
            cred = self._credit_prop(np.asarray(near[own]))
        elif hv is not None:
            cache._update_members()
            if getattr(a, "og_credit_mode", "full") == "split":          # doc 9aw: split credit among the holders
                hv = hv / np.maximum(cache._count, 1)
            for c in cache.entries:
                v = hv[cache.members(c)].sum()
                if v:
                    cred[c] = v / k
        self.og_credit.append((t, cred))
        lo_ = max(t - span, getattr(self, "win_start", 0))          # after an alarm: the post-alarm window only
        self.og_credit = [x for x in self.og_credit if x[0] > lo_]
        miss = qb[~serve]
        if a.og_split:
            miss = miss[og_build_half(miss)]
        self.og_miss = [x for x in self.og_miss if x[0] > lo_]
        past = [x[1] for x in self.og_miss]        # misses of earlier batches only
        self.og_miss.append((t, miss))
        aud_q = np.empty(0, dtype=miss.dtype)
        if getattr(a, "og_cand_audits", False) and self.cal and self.cal[-1][0] == t:
            # audited hits already paid a full search in the background, so their deep lists are free candidates
            c_ = self.cal[-1]
            aud_q = np.asarray(c_[4])[np.asarray(c_[3]) > 1.0]
            n_aud_q = int(len(np.unique(aud_q)))
            miss = np.r_[miss, aud_q].astype(miss.dtype)
        every = getattr(a, "og_every", 0)
        if every:
            # doc 9aw: patch every --og-every requests, not every batch. The batches in between only keep the credits and the
            # window's misses / audited hits. At a patch the window's labeled requests (misses, audited hits) are split at
            # random: one half proposes candidates, the other half's misses score them (nothing is earlier than the window).
            self.og_aud = [x for x in getattr(self, "og_aud", []) if x[0] > lo_] + [(t, aud_q)]
            if (t - a.warmup) % every != 0:
                return
            if not hasattr(self, "og_rng_cad"):
                self.og_rng_cad = np.random.default_rng(a.seed + 19)
            Mq = np.concatenate([x[1] for x in self.og_miss])
            Aq = np.concatenate([x[1] for x in self.og_aud])
            ms = self.og_rng_cad.random(len(Mq)) < 0.5
            as_ = self.og_rng_cad.random(len(Aq)) < 0.5
            miss = np.r_[Mq[ms], Aq[as_]].astype(Mq.dtype)
            past = [Mq[~ms]]
        new = [int(q) for q in np.unique(miss) if int(q) not in cache.entries]
        # doc 9aq: which misses get the deep top-R search (candidates). The other misses still score candidates
        # (their answers are labeled); only their deep lists are not fetched.
        n_miss_new = len(new)
        trig_m = getattr(a, "og_trigger_m", 0)
        if trig_m > 0 and new:
            # cluster trigger: a miss is a candidate if >= trig_m ids of its top-k answer also occur in the answer of another
            # distinct miss within the last --og-trigger-window requests (this batch included)
            D0 = db_view(self.D)
            recent = np.unique(np.concatenate([x[1] for x in self.og_miss if x[0] > t - a.og_trigger_window]))
            cnt = np.bincount(topk_present(D0, recent, k, key="answer").ravel(), minlength=cache.n_db)
            shared = (cnt[topk_present(D0, np.array(new, dtype=np.int64), k, key="answer")] >= 2).sum(axis=1)
            new = [q for q, sh in zip(new, shared) if sh >= trig_m]
        smp = getattr(a, "og_sample", 1.0)
        if smp < 1.0 and new:
            if not hasattr(self, "og_rng"):
                self.og_rng = np.random.default_rng(a.seed + 7)
            new = [q for q in new if self.og_rng.random() < smp]
        self.cost["topR"] += len(new)
        self.cost["new_misses"] = self.cost.get("new_misses", 0) + n_miss_new
        if not past:
            return
        if getattr(a, "og_score_all", False):
            # score on every labeled query of the earlier batches, hits included (audited hits weigh 1 / rate), so
            # the retention slack of the current hits and partial coverage count; strictly earlier than the candidates
            cs = [c_ for c_ in self.cal if t - span < c_[0] < t]
            if not cs:
                return
            qs_ = np.concatenate([np.asarray(c_[4]) for c_ in cs])
            ws_ = np.concatenate([np.asarray(c_[3], dtype=float) for c_ in cs])
            sq, inv_ = np.unique(qs_, return_inverse=True)
            sw = np.maximum(np.rint(np.bincount(inv_, weights=ws_)), 1).astype(np.int64)
        else:
            sq, sw = np.unique(np.concatenate(past), return_counts=True)
        aux = self._aux_memory(new, sq)
        kvals = tuple(K for K in K_VALUES if K <= (K_LIMIT[0] or max(K_VALUES)))
        pairs = [(c, K) for c in new for K in kvals]
        pairs += [(c, K) for c, K0 in cache.entries.items() for K in kvals if K > K0 and c not in cache.shallow]
        if not pairs or not len(sq):
            return
        D = db_view(self.D)
        cs = np.array(sorted({c for c, _ in pairs}), dtype=np.int64)
        tops = topk_present(D, cs, max(kvals))
        row = {int(c): i for i, c in enumerate(cs)}
        pop = GreedyPopulator([tops[row[c], :K] for c, K in pairs], topk_present(D, sq, k, key="answer"),
                              cache.n_db, k, self.T, score_weights=sw.astype(np.int64))
        cache.prepare()
        pop._cache_vectors(np.asarray(cache.cached_ids, dtype=np.int64))
        marginal = bool(getattr(a, "og_marginal", False))
        # vector budget for cached vectors: what is left of M after the shell sample, at the current
        # ratio of memory to cached vectors
        n_c = max(cache.n_cached(), 1)
        per = max(cache.memory() / n_c, 1.0 / a.f)      # 11-26: the shell sample keeps its reserve: balls take at most f of the budget
        # doc 9ar: with a recency segment, greedy keeps to (1 - share) x M; vectors held only by shallow entries
        # are the segment's (greedy's cap counts every cached vector)
        share = getattr(a, "og_recent_share", 0.0)
        sh_only = self._shallow_only_vectors() if share > 0 else 0
        # doc 9as: the mini cache's memory is outside the main cache
        limit = self.M * (1 - share - getattr(a, "mini_cache_share", 0.0)) + sh_only * per
        cap = int(limit / per)
        credit = {}
        for _, cr in self.og_credit:
            for c, v in cr.items():
                credit[c] = credit.get(c, 0.0) + v
        # 11-27 --og-credit-age: an entry added (or grown) less than a window ago has served for only part of the window its rivals'
        # credits and the candidates' gains cover. Its value = the credit it earned + its admission-time predicted gain for the part of
        # the window it was not yet cached (predicted gain x unobserved share); entries older than the window: their credit alone.
        age_credit = bool(getattr(a, "og_credit_age", False))
        batch_gain = {}
        if age_credit:
            if not hasattr(self, "og_added"):
                self.og_added, self.og_gain = {c: 0 for c in cache.entries}, {}
            W_ = max(t - lo_, 1)
            for c in cache.entries:
                obs = t - max(self.og_added.get(c, 0), lo_)
                unobs = max(W_ - obs, 0)
                if unobs > 0 and self.og_gain.get(c, 0.0) > 0:
                    credit[c] = credit.get(c, 0.0) + self.og_gain[c] * unobs / span
        cache._update_members()      # victim order by credit per vector held only by that entry
        size = {c: max(int((cache._count[cache.members(c)] == 1).sum()), 1) for c in cache.entries}
        if a.og_evict == "lru":
            order = sorted(cache.entries, key=lambda c: cache.last_used.get(c, 0))
        else:
            order = sorted(cache.entries, key=lambda c: credit.get(c, 0.0) / size[c])
        order = [c for c in order if c not in cache.shallow]       # the recency segment evicts its own
        # candidates' gains are ORACLE hits on past misses (perfect hit decisions); incumbents'
        # credits are hits actually served under the calibrated cutoff. Put both in served hits:
        # scale gains by rho = served / oracle hits over the same span, from this run's own log (the
        # warm-up's in-sample rates as a prior worth its scoring split); without it candidates
        # always outrank incumbents (many changes per batch, retention below T)
        from simulations.approximate_hits.greedy_population import hits_from_histograms
        # online information only (11-15): served hits are known; the oracle hit rate is
        # estimated from the LABELED requests (misses, weight 1; audited hits, weight 1 / audit
        # rate), never from unaudited hits' retention (a first version used every request's
        # retention from the log: unavailable to a real cache)
        recent = [b for b in self.log if b["t"] > lo_]
        labs = [c for c in self.cal if c[0] > lo_]
        ins = getattr(self, "insample", None) or {}
        n0 = ins.get("n_score", 0)
        n_req = sum(b["n"] for b in recent)
        srv = sum(b["served"] for b in recent) + n0 * ins.get("calibrated_hit_rate", 0.0)
        orc = n0 * ins.get("cache_oracle_hit_rate", 0.0)
        if labs and n_req:
            yy = np.concatenate([c[2] for c in labs])
            ww = np.concatenate([c[3] for c in labs])
            hist = np.bincount(np.rint(yy * k).astype(int), weights=ww, minlength=k + 1)
            hi = np.rint(hist * 1000.0 / max(ww.sum(), 1e-9)).astype(np.int64)   # ~1,000 units
            orc += float(hits_from_histograms(hi, self.T, k)[0]) / max(hi.sum(), 1) * n_req
        rho = float(np.clip(srv / orc, 0.0, 1.0)) if orc > 0 else 1.0
        # --og-kcal (11-15, v2): temporal cross-check per entry size K, in marginal hits on both
        # sides: the span's misses split into an earlier and a later half; the same candidates
        # (this batch's pairs) scored against each half over the current cache; among the
        # candidates of size K that greedy would favor on the earlier half (top fifth by gain per
        # vector), phi_K = their gains on the later half / on the earlier half (clipped to [0, 1];
        # 1 without data). Candidates of size K are ranked by phi_K x gain. Recomputed every 5
        # batches. (v1 compared attributed credits with marginal predictions: shared vectors
        # inflated credits, phi stuck at 1.) At 10% greedy otherwise prefers top-200 / 500 entries
        # whose past coverage does not recur (a hand cap at K 100: SPACEV 0.6 31.2 -> 42.2).
        phi = getattr(self, "og_phi", {}) if a.og_kcal else {}
        if a.og_kcal and (not hasattr(self, "og_phi") or (t - self.og_phi_t) >= 5 * a.batch):
            t_mid = t - span / 2
            pe = [x[1] for x in self.og_miss[:-1] if x[0] <= t_mid]
            pl = [x[1] for x in self.og_miss[:-1] if x[0] > t_mid]
            phi = {}
            if pe and pl:
                gains = []
                for part in (pe, pl):
                    pq, pw = np.unique(np.concatenate(part), return_counts=True)
                    pp = GreedyPopulator([tops[row[c], :K] for c, K in pairs], topk_present(D, pq, k, key="answer"),
                                         cache.n_db, k, self.T, score_weights=pw.astype(np.int64))
                    pp._cache_vectors(np.asarray(cache.cached_ids, dtype=np.int64))
                    dh, _, _ = pp._evaluate_candidates(pp.new_vectors > 0)
                    gains.append((dh, pp.new_vectors.copy()))
                (ge, nv), (gl, _) = gains
                kk = np.array([K for _, K in pairs])
                for K in kvals:
                    m = np.flatnonzero((kk == K) & (nv > 0))
                    if len(m) < 20:
                        continue
                    r = ge[m] / nv[m]
                    top = m[np.argsort(-r)[:max(10, len(m) // 5)]]
                    if ge[top].sum() > 0:
                        phi[K] = float(np.clip(gl[top].sum() / ge[top].sum(), 0.0, 1.0))
            self.og_phi, self.og_phi_t = phi, t
            self.og_phi_log.append((t, dict(phi)))
        kof = np.array([K for _, K in pairs])
        phiv = np.array([phi.get(int(K), 1.0) for K in kof])
        fs_ratio, fs_add, fs_evict, fs_heap = None, False, False, []
        fs = getattr(a, "og_foresight", "none")
        if fs != "none" and not marginal and self.lam is not None:
            # doc 9aw, headroom diagnostic (FORESIGHT, not a policy): score by future served hits, i.e. requests the hit
            # model would serve at the current lambda among the next --og-foresight-w requests, with the entry added
            # (candidates: the --og-foresight-top best by coverage gain) or removed (incumbents), tried on the real cache;
            # only future requests whose backend top-k overlaps the entry's vectors are re-scored; scaled by span / W to the
            # credits' units. Lazy greedy: the chosen candidate's gain and the next victim's loss are re-evaluated against
            # the CURRENT cache (changes are applied as they are made) before they are acted on.
            import heapq
            W = int(getattr(a, "og_foresight_w", 2000))
            fut = np.asarray(self.stream[t:t + W], dtype=np.int64)
            if len(fut):
                A = topk_present(D, fut, k, key="answer")
                scale = span / len(fut)

                def affected(vecs):
                    return np.flatnonzero(np.isin(A, vecs).any(axis=1))

                def n_served(idx):
                    sc, _, _ = cache.scores(fut[idx], self.model)
                    return int((sc >= self.lam).sum())

                def fs_gain(j):
                    c, K = pairs[j]
                    idx = affected(tops[row[c], :K])
                    if not len(idx):
                        return 0.0
                    before = n_served(idx)
                    K0, lu = cache.entries.get(c), cache.last_used.get(c)
                    cache.add(c, K)
                    after = n_served(idx)
                    if K0 is None:
                        cache.remove(c)
                    else:
                        cache.add(c, K0)
                        if lu is not None:
                            cache.last_used[c] = lu
                    return scale * (after - before) / max(int(pop.new_vectors[j]), 1)

                def fs_loss(v):
                    idx = affected(cache.members(v))
                    if not len(idx):
                        return 0.0
                    before = n_served(idx)
                    K0, lu = cache.entries[v], cache.last_used.get(v)
                    cache.remove(v)
                    after = n_served(idx)
                    cache.add(v, K0)
                    if lu is not None:
                        cache.last_used[v] = lu
                    return scale * (before - after)

                fs_add, fs_evict = fs in ("add", "both"), fs in ("evict", "both")
                if fs_add:
                    r0 = np.where(pop.new_vectors > 0, phiv * pop._evaluate_candidates(pop.new_vectors > 0)[0]
                                  / np.maximum(pop.new_vectors, 1), -1.0)
                    fs_ratio = np.full(len(pairs), -1.0)
                    for j in np.argsort(-r0)[:int(getattr(a, "og_foresight_top", 200))]:
                        if r0[j] <= 0:
                            break
                        g = fs_gain(j)
                        fs_ratio[j] = g if g > 0 else -1.0
                if fs_evict:
                    cache._update_members()
                    for v in [c for c in cache.entries if c not in cache.shallow]:
                        fs_heap.append((fs_loss(v) / size[v], v))
                    heapq.heapify(fs_heap)
        # vectors an eviction actually frees: those no other remaining entry holds
        cache._update_members()
        cnt = cache._count.copy()
        vi, freed, victims, chosen = 0, 0, [], []
        if marginal:
            victims, chosen, diag0 = self._exchange_marginal(pop, pairs, tops, row, cache, cap, phiv, set(new))
        while not marginal:
            alive = (pop.new_vectors > 0)
            if not alive.any():
                break
            d_hits, _, _ = pop._evaluate_candidates(alive)
            if "diag0" not in locals():
                newset = set(new)
                pos = np.flatnonzero(alive & (d_hits > 0))
                diag0 = {"cand_pairs": int(alive.sum()), "pairs_with_gain": int(len(pos)), "new_misses": len(newset),
                         "new_misses_with_gain": len({pairs[j][0] for j in pos if pairs[j][0] in newset})}
            ratio = np.where(alive, rho * phiv * d_hits / np.maximum(pop.new_vectors, 1), -1.0)
            if fs_ratio is not None:
                ratio = np.where(alive, fs_ratio, -1.0)
            j = int(np.argmax(ratio))
            if ratio[j] <= (getattr(a, "exchange_read_weight", 1.0) if getattr(a, "exchange_read_cost", 0) else 0):
                break
            if fs_add:                                  # lazy greedy: re-evaluate against the current cache
                g = fs_gain(j)
                fs_ratio[j] = g if g > 0 else -1.0
                rest = np.delete(ratio, j)
                if g <= 0 or (len(rest) and g < rest.max()):
                    continue
                ratio[j] = g
            need = pop.cache_size + int(pop.new_vectors[j]) - (cap + freed)
            while need > 0 and fs_evict:                # lazy min-heap of future served loss per freed vector
                while fs_heap and (fs_heap[0][1] in chosen or fs_heap[0][1] not in cache.entries):
                    heapq.heappop(fs_heap)
                if not fs_heap:
                    break
                _, v = heapq.heappop(fs_heap)
                mv = cache.members(v)
                own = int((cnt[mv] == 1).sum())
                if own == 0:
                    continue
                l = fs_loss(v) / own
                if fs_heap and l > fs_heap[0][0] + 1e-12:
                    heapq.heappush(fs_heap, (l, v))
                    continue
                if l >= ratio[j]:
                    heapq.heappush(fs_heap, (l, v))
                    break
                cnt[mv] -= 1
                victims.append(v)
                freed += own
                need -= own
                cache.remove(v)                         # applied now: later evaluations see it
            while need > 0 and not fs_evict and vi < len(order):
                v = order[vi]
                if v in chosen:
                    vi += 1
                    continue
                mv = cache.members(v)
                own = int((cnt[mv] == 1).sum())       # freed if v goes (shared ones stay cached)
                if own == 0:
                    vi += 1
                    continue
                if a.og_evict == "utility" and credit.get(v, 0.0) / own >= ratio[j]:
                    break
                cnt[mv] -= 1
                victims.append(v)
                freed += own
                need -= own
                vi += 1
            if need > 0:
                break
            if a.og_kcal or fs_ratio is not None:
                if fs_ratio is not None:
                    fs_ratio[j] = -1.0
                # commit j itself (the populator's own step ranks without phi)
                vecs = pop.cand_v[pop.cand_ptr[j]:pop.cand_ptr[j + 1]]
                pop._cache_vectors(vecs[~pop.cached[vecs]])
                pop.selected.append(j)
                chosen.append(pairs[j][0])
                if fs_add or fs_evict:
                    c_, K_ = pairs[j]
                    if cache.entries.get(c_, 0) < K_:
                        cache.add(c_, K_)
                        cache.last_used[c_] = t
                continue
            res = pop.step(cap + freed)
            if res is None:
                break
            chosen.append(pairs[res["candidate"]][0])
            if age_credit:
                # 11-27 --og-credit-age: remember the admission-time predicted gain (served units over the window) of the chosen pair
                jj_ = res["candidate"]
                c_a = pairs[jj_][0]
                batch_gain[c_a] = batch_gain.get(c_a, 0.0) + float(rho * phiv[jj_] * d_hits[jj_])
            if fs_evict:
                c_, K_ = pairs[res["candidate"]]
                if cache.entries.get(c_, 0) < K_:
                    cache.add(c_, K_)
                    cache.last_used[c_] = t
        if a.og_fresh:
            # fresh admission (11-15): a new miss has no evidence of its own; its expected value is
            # measured in hindsight on this run: earlier misses of the window, as if admitted at
            # each K, against the later misses (gain over the current cache per new vector, mean
            # over the earlier misses). New misses not chosen above are admitted at the best K
            # while that value beats the next victim's credit per vector.
            t_mid = t - span / 2
            pe = [x[1] for x in self.og_miss[:-1] if x[0] <= t_mid]
            pl = [x[1] for x in self.og_miss[:-1] if x[0] > t_mid]
            if pe and pl:
                early = np.unique(np.concatenate(pe))
                lq, lw = np.unique(np.concatenate(pl), return_counts=True)
                early = early[~np.isin(early, lq)][:4000]        # no self-service
                if len(early) and len(lq):
                    te = topk_present(D, early, max(kvals))
                    fp = [(i, K) for i in range(len(early)) for K in kvals]
                    pop2 = GreedyPopulator([te[i, :K] for i, K in fp], topk_present(D, lq, k, key="answer"),
                                           cache.n_db, k, self.T, score_weights=lw.astype(np.int64))
                    pop2._cache_vectors(np.asarray(cache.cached_ids, dtype=np.int64))
                    dh, _, _ = pop2._evaluate_candidates(pop2.new_vectors > 0)
                    best_K, best_v = None, 0.0
                    for K in kvals:
                        m = np.array([kk == K for _, kk in fp])
                        v = rho * dh[m].sum() / max(pop2.new_vectors[m].sum(), 1)
                        if v > best_v:
                            best_K, best_v = K, v
                    # the later part spans (t - t_mid) requests; credits span `span`: same units
                    best_v *= span / max(t - t_mid, 1)
                    self.og_fresh_log.append((t, best_K, best_v))
                    if best_K is not None:
                        for c in [c for c in new if c not in chosen]:
                            add_v = int((~pop.cached[tops[row[c], :best_K]]).sum())
                            need = pop.cache_size + add_v - (cap + freed)
                            while need > 0 and vi < len(order):
                                v = order[vi]
                                if v in chosen:
                                    vi += 1
                                    continue
                                mv = cache.members(v)
                                own = int((cnt[mv] == 1).sum())
                                if own == 0:
                                    vi += 1
                                    continue
                                if credit.get(v, 0.0) / own >= best_v:
                                    break
                                cnt[mv] -= 1
                                victims.append(v)
                                freed += own
                                need -= own
                                vi += 1
                            if need > 0:
                                break
                            j = pairs.index((c, best_K))
                            vecs = pop.cand_v[pop.cand_ptr[j]:pop.cand_ptr[j + 1]]
                            pop._cache_vectors(vecs[~pop.cached[vecs]])
                            pop.selected.append(j)
                            chosen.append(c)
        if getattr(a, "og_admit_all", 0):
            # diagnosis: admit every new miss not chosen above at K = og_admit_all (as LRU does), evicting
            # least recently used entries (not this batch's choices) to make room
            Ka = int(a.og_admit_all)
            lru_order = sorted((c for c in cache.entries if c not in cache.shallow), key=lambda c: cache.last_used.get(c, 0))
            cache._update_members()
            cnt = cache._count.copy()
            for v in victims:
                cnt[cache.members(v)] -= 1
            gone = set(victims)
            li = 0
            for c in [c for c in new if c not in chosen and c not in cache.entries]:
                kk = min(Ka, tops.shape[1])
                add_v = int((~pop.cached[tops[row[c], :kk]]).sum()) if c in row else 0
                if c not in row:
                    continue
                need = pop.cache_size + add_v - (cap + freed)
                while need > 0 and li < len(lru_order) and not getattr(a, "og_admit_noevict", False):
                    v = lru_order[li]
                    li += 1
                    if v in gone or v in chosen:
                        continue
                    mv = cache.members(v)
                    own = int((cnt[mv] == 1).sum())
                    cnt[mv] -= 1
                    gone.add(v)
                    victims.append(v)
                    freed += own
                    need -= own
                if need > 0:
                    break
                vecs = tops[row[c], :kk]
                vecs = vecs[~pop.cached[vecs]]
                pop._cache_vectors(vecs)
                pairs.append((c, kk))
                pop.selected.append(len(pairs) - 1)
                chosen.append(c)
                self.cost["admit_all"] = self.cost.get("admit_all", 0) + 1
        og_diag = None
        if getattr(a, "og_diag", False):
            # 11-27 diagnostic (population collapse): who leaves and who comes in this batch, before the changes are applied.
            # shared = share of an entry's vectors that at least one other entry also holds; credit per owned vector = the eviction key
            from collections import Counter
            cache._update_members()
            cnt_ = cache._count

            def _shared(c):
                m_ = cache.members(c)
                return float((cnt_[m_] >= 2).mean()) if len(m_) else 0.0
            vic = [v for v in victims if v in cache.entries]
            inc = [c for c in cache.entries if c not in cache.shallow]
            sel = [pairs[jj] for jj in pop.selected]
            og_diag = {
                "victims": {"n": len(vic), "K_mean": float(np.mean([cache.entries[v] for v in vic])) if vic else None,
                            "shared_mean": float(np.mean([_shared(v) for v in vic])) if vic else None,
                            "credit_per_own_mean": float(np.mean([credit.get(v, 0.0) / size.get(v, 1) for v in vic])) if vic else None,
                            "zero_credit": int(sum(credit.get(v, 0.0) == 0 for v in vic)),
                            "K_hist": {int(k_): int(n_) for k_, n_ in Counter(cache.entries[v] for v in vic).items()}},
                "added": {"n": len(sel), "n_new": int(sum(c not in cache.entries for c, _ in sel)),
                          "K_hist": {int(k_): int(n_) for k_, n_ in Counter(K for _, K in sel).items()}},
                "cache": {"K_mean": float(np.mean([cache.entries[c] for c in inc])) if inc else None,
                          "shared_mean": float(np.mean([_shared(c) for c in inc])) if inc else None,
                          "credit_per_own_median": float(np.median([credit.get(c, 0.0) / size.get(c, 1) for c in inc])) if inc else None}}
        for v in victims:
            if v in cache.entries:
                cache.remove(v)
                if age_credit:
                    self.og_added.pop(v, None)
                    self.og_gain.pop(v, None)
        for jj in pop.selected:
            c, K = pairs[jj]
            if cache.entries.get(c, 0) < K:
                cache.add(c, K)
                cache.last_used[c] = t
                if age_credit:              # added or grown now: its credit so far covers the old ball (or nothing)
                    self.og_added[c] = t
                    self.og_gain[c] = batch_gain.get(c, 0.0)
        mem = cache.memory()
        if mem > limit:             # shell growth: trim old entries by the victim order, then the
            # latest additions (lowest gain per vector first, i.e. last chosen first)
            for v in [v for v in order if v not in chosen] + chosen[::-1]:
                if mem <= limit or len(cache.entries) <= 1:
                    break
                if v in cache.entries:
                    cache.remove(v)
                    mem = cache.memory()
        if every:
            self._patched_at = t
            lo2 = max(t - every, getattr(self, "win_start", 0))
            pool = np.asarray(self.stream[max(lo2, 0):t], dtype=np.int64)
            if len(pool):
                if not hasattr(self, "og_rng_ref"):
                    self.og_rng_ref = np.random.default_rng(a.seed + 23)
                pick = self.og_rng_ref.choice(pool, min(a.min_ref, len(pool)), replace=False)
                self.ref_sample = cache.scores(pick, self.model)[0]
        self.og_log.append({**locals().get("diag0", {}), "free_vectors": int(cap + freed - pop.cache_size),
                            "cand_audited_hits": locals().get("n_aud_q", 0), "n_new": len(new),
                            "n_scoring_queries": int(len(sq)), "scoring_weight": int(np.sum(sw)),
                            "t": t, "realized_prev": self._og_realized, "rho": rho, "added": len(pop.selected), "evicted": len(victims), "aux": aux,
                            "entries": len(cache.entries), "cached": cache.n_cached(), "shallow": len(cache.shallow),
                            **({"diag": og_diag} if og_diag is not None else {})})

    # -- database events ---------------------------------------------------

    def apply_events(self, s):
        """Apply inserts / deletes scheduled before stream position s. Cache
        upkeep cost: one distance per (insert, entry center); maintained
        labels: one per (insert, stored calibration query)."""
        ev = self.ev
        if ev is None:
            return 0
        j = int(np.searchsorted(ev["t"], s, side="right"))
        if j <= self.ev_i:
            return 0
        tm = self._install_update_timers()
        sl = slice(self.ev_i, j)
        ins = ev["insert"][sl]
        ids = ev["id"][sl]
        pres = self.D["present"]
        with tm.step("sim_presence"):
            pres[ids[ins]] = True
            pres[ids[~ins]] = False
            self._last_ins = np.asarray(ids[ins], dtype=np.int64)      # 11-27: for the update-cost probe (_update_probe)
        self.ev_i = j
        n_ins = int(ins.sum())
        tm.n_ins += n_ins
        tm.n_del += int(len(ins) - n_ins)
        lists_mode = getattr(self.a, "delete_rule", "oracle") != "oracle" or getattr(self.a, "insert_check", "linear") != "linear"
        if not lists_mode or getattr(self.a, "insert_check", "linear") == "linear":
            self.cost["center_checks"] += n_ins * len(self.cache.entries)
        if self.maintained:
            self.cost["label_updates"] += n_ins * sum(len(c[4]) for c in self.cal)
        if self.D.get("labels") is not None and n_ins:
            self._insert_into_rows(self._last_ins)
        if not (getattr(self.a, "no_maintain", False) and getattr(self.a, "cache_impl", "python") == "core"):
            with tm.step("data_changed_own"):
                self.cache.data_changed(ids)
            if lists_mode:
                st = self.cache.update_stats
                if getattr(self.a, "insert_check", "linear") != "linear":
                    self.cost["center_checks"] += st["center_checks"]
                    self.cost["center_graph_distances_est"] = self.cost.get("center_graph_distances_est", 0) + st["graph_distances_est"]
                self.cost["delete_reads"] = self.cost.get("delete_reads", 0) + st["reads"]
                self.cost["delete_searches"] = self.cost.get("delete_searches", 0) + st["searches"]
                st.update(center_checks=0, graph_distances_est=0, reads=0, searches=0)
        if self.a.method != "lru" and self.cache.memory() > self.M:
            self.cache.set_p_to_fill()
        if __import__("os").environ.get("CORE_CHECK") and hasattr(self.cache, "check"):
            logger.info(f"CORE_CHECK after updates: {self.cache.check()} cached vectors, {len(self.cache.entries)} entries, p {self.cache.p:.3f}")
        if self.a.method == "ogreedy" and n_ins:
            with tm.step("trim_after_updates"):
                self._trim_after_updates()
        self.cal_stale = True
        return j - sl.start

    def _install_update_timers(self):
        """Time the cache update methods from here; the cache files stay as they are."""
        tm = self.__dict__.setdefault("_update_timers", UpdateTimers())
        cache = self.cache
        if getattr(cache, "_update_timers_on", False):
            return tm
        for name in ("_apply_inserts", "_core_update", "_set_list_geo", "_refill"):
            if not hasattr(cache, name):
                continue
            if name == "_apply_inserts":
                inner = getattr(cache, name)

                def run_inserts(*args, _inner=inner, **kwargs):
                    tm.in_insert = True
                    try:
                        return _inner(*args, **kwargs)
                    finally:
                        tm.in_insert = False

                setattr(cache, name, run_inserts)
                tm.wrap(cache, name, "insert_handling")
            elif name == "_refill":
                tm.wrap(cache, name,
                        lambda: "refill_insert" if tm.in_insert else "refill_delete")
            else:
                label = "core_update" if name == "_core_update" else "list_geo"
                tm.wrap(cache, name, label)
        cache._update_timers_on = True
        return tm

    def _insert_into_rows(self, ins):
        """Backend labels only. An entry's stored list is the backend's answer at the time of its request, so it cannot hold a
        vector inserted later. As in a real cache, each insert is compared with every entry center and joins the lists of
        the entries whose outer radius (the R-th present vector, the edge of the shell) it falls inside, at its distance rank.
        data_changed then moves the ball's farthest vector out to the shell and draws the new shell vectors' samples as
        for any other shell vector. Rows are patched in place; the CPU time is counted in the update cost (check_cpu_s)."""
        import time as _t
        tm = Sim._install_update_timers(self)
        c0 = _t.process_time()
        rc = 0.0
        cache, D = self.cache, self.D
        if len(ins) and cache.entries and hasattr(cache, "geo"):
            setup = tm.step("sim_row_setup")
            setup.__enter__()
            cs = np.fromiter(cache.entries.keys(), dtype=np.int64, count=len(cache.entries))
            C = np.ascontiguousarray(np.asarray(D["q"][cs], np.float32))
            c_sq = (C * C).sum(axis=1)
            rows = self.__dict__.setdefault("_row_sq", {})
            edge = np.empty(len(cs), dtype=np.float32)
            rc0 = _t.process_time()
            rc = 0.0
            for i, c in enumerate(cs.tolist()):
                row = D["rank"][c]
                dr = rows.get(c)
                if dr is None:
                    r0 = _t.process_time()
                    ok = row >= 0
                    d = ((np.asarray(D["db"][np.where(ok, row, 0)], np.float32) - D["q"][c]) ** 2).sum(axis=1)
                    dr = rows[c] = np.where(ok, d, np.inf).astype(np.float32)
                    rc += _t.process_time() - r0
                edge[i] = dr[min(cache.geo[c][1], len(row)) - 1]
            setup.__exit__(None, None, None)
            hits = {}
            chunk = max(256, min(8192, int(3e7 // len(cs))))
            for lo in range(0, len(ins), chunk):
                with tm.step("sim_fetch_inserts"):
                    X = np.asarray(D["db"][ins[lo:lo + chunk]], np.float32)
                    X = np.ascontiguousarray(X)
                with tm.step("check_distances"):
                    d = sq_dist(X, C, c_sq)
                    ii, jj = np.nonzero(d <= edge[None, :])
                    for i, j in zip(ii.tolist(), jj.tolist()):
                        found = (float(d[i, j]), int(ins[lo + i]))
                        hits.setdefault(int(cs[j]), []).append(found)
            patch = tm.step("list_patch")
            patch.__enter__()
            for c, found in hits.items():
                row, dr = D["rank"][c], rows[c]
                new = [(dx, x) for dx, x in sorted(found) if x not in row]
                if not new:
                    continue
                pos = np.searchsorted(dr, [dx for dx, _ in new], side="left")
                row2 = np.insert(row, pos, [x for _, x in new])
                dr2 = np.insert(dr, pos, [dx for dx, _ in new])
                # the list keeps its length: deleted ids and padding leave first (farthest first), then the farthest vectors
                gone = (row2 < 0) | ~D["present"][np.maximum(row2, 0)]
                drop = np.flatnonzero(gone)[::-1][:len(row2) - len(row)].tolist()
                if len(drop) < len(row2) - len(row):
                    left = np.setdiff1d(np.arange(len(row2)), drop)
                    drop += left[::-1][:len(row2) - len(row) - len(drop)].tolist()
                keep = np.ones(len(row2), bool)
                keep[drop] = False
                D["rank"][c] = row2[keep]
                rows[c] = dr2[keep]
            patch.__exit__(None, None, None)
            self._check_pairs = getattr(self, "_check_pairs", 0) + sum(len(v) for v in hits.values())
            self._rowcache_cpu = getattr(self, "_rowcache_cpu", 0.0) + rc
        else:
            rc = 0.0
        self._check_cpu = getattr(self, "_check_cpu", 0.0) + _t.process_time() - c0 - rc

    def _refresh_labels(self, lab, start, stop):
        """Backend labels of requests [start, stop): every request's answer row is its own label. The deep row (the stored list
        a cache entry is built from) is written only for queries that are not entries: a cached center's list is what its
        admission fetched, changed by inserts and deletes only (the tag grows or shrinks an entry from that same list, and never
        re-admits a query that is already an entry, _ogreedy_step)."""
        ids = lab.ids[start:stop]
        if not len(ids):
            return
        lab.refresh(self.D["answer"], None, start, stop)
        entries = self.cache.entries
        free = np.fromiter((int(i) not in entries for i in ids), dtype=bool, count=len(ids))
        self.cost["label_rows_protected"] = self.cost.get("label_rows_protected", 0) + int((~free).sum())
        self.D["rank"][ids[free]] = lab.deep[start:stop][free]
        rows = self.__dict__.setdefault("_row_sq", {})
        for i in np.unique(ids[free]).tolist():
            rows.pop(int(i), None)

    def _take_check(self):
        """Check CPU seconds, (insert, entry) pairs and the CPU of first computing each center's row distances (simulator bookkeeping:
        a real cache stores the radius), since the last record, for the update-cost record."""
        out = {"check_cpu_s": getattr(self, "_check_cpu", 0.0), "check_pairs": getattr(self, "_check_pairs", 0),
               "rowcache_cpu_s": getattr(self, "_rowcache_cpu", 0.0)}
        self._check_cpu, self._check_pairs, self._rowcache_cpu = 0.0, 0, 0.0
        tm = self.__dict__.get("_update_timers")
        if tm is not None:
            out["parts"] = tm.take()
        return out

    def _deliver_updates(self, pos):
        """--deliver-updates request: apply the updates scheduled up to request pos, in the middle of a batch, and record their
        cost like the batch-start call does."""
        import time as _t
        u0, c0 = _t.perf_counter(), _t.process_time()
        n = self.apply_events(pos)
        if n:
            rec = {"t": int(pos), "events": int(n), "s": _t.perf_counter() - u0, "cpu_s": _t.process_time() - c0}
            rec.update(self._take_check())
            if getattr(self.a, "update_probe", True):
                rec.update(self._update_probe())
            self.cost.setdefault("updates", []).append(rec)
            self._count_waiting(self._last_ins)
        return n

    def _note_waiting(self, missed):
        """Counter only: misses of this batch that are not entries yet."""
        for q in np.asarray(missed).tolist():
            if q not in self.cache.entries:
                self._waiting.setdefault(q, [])

    def _count_waiting(self, ins):
        """Counter only, outside the update cost. Per waiting miss, keep the inserts
        that land within the last present vector of its stored list."""
        if not self._waiting or not len(ins):
            return
        D = self.D
        X = np.ascontiguousarray(np.asarray(D["db"][ins], np.float32))
        for c, found in self._waiting.items():
            row = D["rank"][c]
            row = row[row >= 0]
            row = row[D["present"][row]]
            if not len(row):
                continue
            q = np.asarray(D["q"][c], np.float32)
            edge = ((np.asarray(D["db"][row[-1]], np.float32) - q) ** 2).sum()
            inside = ((X - q) ** 2).sum(axis=1) <= edge
            if inside.any():
                found.append(np.asarray(ins)[inside])

    def _close_waiting(self):
        """Counter only, at the batch end: count the pairs of candidates that were
        admitted as entries in this batch, and the distinct inserts among them."""
        cost = self.cost
        ids = [x for c, f in self._waiting.items() if c in self.cache.entries
               for x in f]
        if ids:
            ids = np.concatenate(ids)
            cost["waiting_pairs"] = cost.get("waiting_pairs", 0) + len(ids)
            cost["waiting_inserts"] = (cost.get("waiting_inserts", 0)
                                       + len(np.unique(ids)))
        self._waiting = {}

    def _ball_units(self):
        """Pool vectors charged to the balls: cached vectors plus, under bytes accounting, every structure but the shell samples."""
        cache = self.cache
        extra = cache.overhead_units() if getattr(cache, "acct", None) is not None else 0.0
        return cache.n_cached() + extra

    def _trim_after_updates(self):
        """Least recently used entries leave until the balls fit their share f x M again (bytes accounting charges the graphs
        and entry structures too), then p is re-set to fill and total charged memory is held to M."""
        cache = self.cache
        ball_cap = self.a.f * self.M * (1 - getattr(self.a, "mini_cache_share", 0.0))
        order = sorted(cache.entries, key=lambda c: cache.last_used.get(c, 0))
        evicted = 0
        for c in order:
            if self._ball_units() <= ball_cap and cache.memory() <= self.M:
                break
            cache.remove(c)
            evicted += 1
            cache.set_p_to_fill()
        if evicted:
            self.cost["evicted_after_update"] = self.cost.get("evicted_after_update", 0) + evicted
            cache.set_p_to_fill()

    def _update_probe(self, chunk=8192):
        """11-27: what finding the affected entries costs a real cache. The simulator finds them by looking the changed ids up in each
        entry's precomputed ranking (data_changed), which a real cache cannot do. A real cache computes the distance from every
        inserted vector to every entry's center and compares it with the entry's outer radius (its R-th present vector: the edge of
        its shell). This times exactly that, brute force in chunks, with the vectors already in memory (an insert arrives with its
        vector; loading them from the simulator's memmap is not timed). Deletes need no distances (an id -> entries map), so they are
        not probed. Returns wall and CPU seconds and the (insert, entry) pairs found inside an outer radius."""
        ins = getattr(self, "_last_ins", None)
        cache = self.cache
        if self.D.get("labels") is not None:        # the check of _insert_into_rows is this brute force, counted in check_cpu_s
            return {}
        if ins is None or not len(ins) or not cache.entries or not hasattr(cache, "geo"):
            return {}
        if getattr(cache, "delete_rule", "oracle") != "oracle":
            return {}
        import time as _t
        cs = np.fromiter(cache.entries.keys(), dtype=np.int64, count=len(cache.entries))
        C = np.ascontiguousarray(np.asarray(self.D["q"][cs], np.float32))
        c_sq = (C * C).sum(axis=1)
        last = np.array([self.D["rank"][c][max(cache.geo[c][1], 1) - 1] for c in cs.tolist()], dtype=np.int64)
        V = np.asarray(self.D["db"][last], np.float32)
        r2 = ((C - V) ** 2).sum(axis=1)          # entry metadata (one float each), kept by a real cache; not timed
        wall = cpu = 0.0
        pairs = 0
        for lo in range(0, len(ins), chunk):
            X = np.ascontiguousarray(np.asarray(self.D["db"][ins[lo:lo + chunk]], np.float32))
            w0, c0 = _t.perf_counter(), _t.process_time()
            d = sq_dist(X, C, c_sq)
            pairs += int((d <= r2[None, :]).sum())
            wall += _t.perf_counter() - w0
            cpu += _t.process_time() - c0
        self._last_ins = None
        return {"probe_s": wall, "probe_cpu_s": cpu, "probe_inserts": int(len(ins)), "probe_centers": int(len(cs)),
                "probe_pairs": pairs}

    # -- main loop ---------------------------------------------------------

    # -- pool statistics (doc 9ai): how much of a hit's answer one cache entry could give ------------------
    def _pool_acc(self, qs, serve, near):
        """For each served request (the cache in force when it was served): distinct entries holding a served
        vector, the size of a greedy set cover of the served vectors by entries, the most served vectors one
        entry holds, and the best retention (vs the backend's top-k) any single entry's ball gives."""
        if not serve.any():
            return
        cache, k = self.cache, self.k
        holders = getattr(cache, "_holders", None)
        if holders is None:                       # online_sim.Cache: build vector -> entries for this call
            holders = {}
            for c in cache.entries:
                for v in cache.members(c).tolist():
                    holders.setdefault(v, set()).add(c)
        P = self._pool
        for q, nn in zip(np.asarray(qs)[serve], np.asarray(near)[serve]):
            nn = [int(v) for v in nn[:k]]
            hold = {}
            for v in nn:
                for c in holders.get(v, ()):
                    hold.setdefault(c, set()).add(v)
            left, cover = set(nn), 0
            while left and hold:
                c = max(hold, key=lambda e: len(hold[e] & left))
                if not hold[c] & left:
                    break
                left -= hold[c]
                cover += 1
            ans = set(topk_present(self.D, [int(q)], k, key="answer")[0].tolist())
            best_ret = max((len(set(cache.members(c).tolist()) & ans) for c in hold), default=0) / k
            P["hits"] += 1
            P["holders"] += len(hold)
            P["cover"] += cover
            P["best_cov"] += max((len(x) for x in hold.values()), default=0) / k
            P["single_ret"] += best_ret

    # -- timing (doc 9ah): the request path through the core, one request at a time ------------
    def _timed_lookup(self, q, t):
        """One request: the core's lookup (stage 1, decision, stage 2 on a hit) timed; a miss is charged that
        request's measured DiskANN time (composed, --timing-compose); the would-be served answer of a miss
        (its label) is computed untimed. Every --timing-every-th request after the warm-up is recorded."""
        import time as _t
        cache, T = self.cache, self.timing
        cache.sync(self.model)
        x = np.ascontiguousarray(np.asarray(self.D["q"][q], np.float32))
        lam = self.lam if (self.lam is not None and cache.n_cached() >= self.k) else float("inf")
        if t < getattr(self, "hold_until", 0):        # 11-27 fix: a hold (zero-risk alarm, debt stop) also holds timed runs
            lam = float("inf")
        a0 = _t.perf_counter()
        r = cache.core.lookup(x, float(lam), int(cache.ef1), int(cache.ef2))
        dt = _t.perf_counter() - a0
        near = np.asarray(r.near, dtype=np.int64)
        if not r.hit and (cache.ef2 or getattr(cache, "serve_balls", 0)):
            near = np.asarray(cache.core.serve(x, int(cache.ef2)), dtype=np.int64)
        if len(near) < self.k:
            near = np.concatenate([near, np.zeros(self.k - len(near), np.int64)])
        pos = t - self.a.warmup
        if pos % T["every"] == 0:
            charge = 0.0 if r.hit else self._compose_ms(pos)
            T["lat"].append(dt + charge)
            T["hit"].append(bool(r.hit))
            T["dt"].append(dt)                     # the cache path alone (doc 9ap: replayed by throughput_replay.py)
            T["stages"].append((r.t_knn, r.t_balls, r.t_shell, r.t_model, r.t_serve))
            if r.hit and getattr(cache, "serve_cert", False):
                T["cert_hits"] = T.get("cert_hits", 0) + int(bool(r.cert))
                T["served_hits"] = T.get("served_hits", 0) + 1
        return np.array([r.score]), np.array([bool(r.hit)]), near[None, :self.k]

    def _compose_ms(self, pos):
        """Backend time charged to a miss at request position pos: the composed array holds every --timing-compose-every-th request
        (default --timing-every), so position pos takes the entry of its block; beyond the array, its mean."""
        T = self.timing
        j = pos // T["compose_every"]
        return float(T["compose"][j]) if 0 <= j < len(T["compose"]) else float(np.mean(T["compose"]))

    def cache_state(self):
        """The current cache as the timing harness's hit path takes it (eval_timing.FastHitPath):
        cached vector ids, entry centers and radii, the shell sample (ids and the b-bit vectors as
        used), model coefficients, lambda, k, sampling rate, budget."""
        c = self.cache
        (c.full_prepare if hasattr(c, "full_prepare") else c.prepare)()
        mp = self.model.params
        return dict(cached_ids=c.cached_ids, centers=c.centers, radius=c.radius,
                    samp_ids=c.samp_ids, sv=c.sv, mu=mp["mu"], sd=mp["sd"], coef=mp["coef"],
                    intercept=mp["intercept"], lam=np.nan if self.lam is None else self.lam,
                    k=self.k, p=c.p, bits=c.bits, budget=self.M, memory=c.memory(),
                    entry_samp=np.concatenate(c.entry_samp) if c.entry_samp else np.empty(0, int),
                    entry_samp_off=np.cumsum([0] + [len(x) for x in c.entry_samp]),
                    shell_scope=c.shell_scope)

    def save_state(self, path):
        """Cache state after warm-up for eval_timing.py: cached vector ids,
        entry centers and radii, the shell sample (ids and the b-bit vectors
        as used), model coefficients, lambda, k; plus the warm-up length."""
        c = self.cache
        # the simulator's own scores for the next queries, to validate the
        # per-query re-implementation in eval_timing.py
        test_q = self.stream[self.a.warmup:self.a.warmup + 3000]
        st = self.cache_state()
        test_scores = self.model(c.features(test_q)[0])
        np.savez(path, **st, warmup=self.a.warmup, test_q=test_q, test_scores=test_scores,
                 # calibration labels at save time (the warm-up's calibration set): the timing
                 # harness seeds its recalibration with them, as the simulator keeps them
                 cal_t=np.concatenate([np.full(len(x[1]), x[0]) for x in self.cal]) if self.cal else np.empty(0),
                 cal_s=np.concatenate([x[1] for x in self.cal]) if self.cal else np.empty(0),
                 cal_y=np.concatenate([x[2] for x in self.cal]) if self.cal else np.empty(0),
                 cal_w=np.concatenate([x[3] for x in self.cal]) if self.cal else np.empty(0),
                 cal_q=np.concatenate([x[4] for x in self.cal]) if self.cal else np.empty(0, int),
                 fit_q=getattr(self, "fit_q", np.empty(0, int)),
                 lam_start=np.nan if getattr(self, "lam_start", None) is None else self.lam_start)
        logger.info(f"saved cache state to {path}")

    def run(self, method):
        a, rng, cache = self.a, self.rng, self.cache
        self.warmup()
        if getattr(a, "save_state", None):
            self.save_state(a.save_state)
        p_lru = cache.p
        self.og_credit, self.og_miss, self.og_log, self.og_fresh_log = [], [], [], []
        self.og_pred, self.og_phi_log = {}, []
        self.served_pos, self.audit_pos = [], []
        from collections import OrderedDict
        xt = getattr(a, "mini_cache_share", 0.0)
        self.mini = OrderedDict() if xt > 0 else None
        # an entry: the query's key plus its k result vectors (hits return vectors, as Aker's cache does), so k
        # vectors per entry (the key and ids are negligible; vectors shared with the main cache are not deduplicated)
        self.mini_entry_cost = float(self.k)
        self.mini_cap = int(xt * self.M / self.mini_entry_cost)
        if self.mini is not None and method != "ogreedy":
            raise SystemExit("--mini-cache-share: continuous greedy (ogreedy) only")
        if self.mini is not None:            # mini cache seeded with the warm-up's requests (all answered by the backend)
            for q in np.asarray(self.stream[:a.warmup]).tolist():
                self._mini_admit(q)
        last_alarm = None
        last_check = a.warmup
        pending = []                # scheduled post-alarm rebuild checks (times)
        hits_prev = None
        self.debt = 0.0             # 11-27 debt technique: measured shortfall since the last stop (--debt-budget)
        for s in range(a.warmup, len(self.stream), a.batch):
            qb = self.stream[s:s + a.batch]
            t = s + len(qb)
            nxt = getattr(self, "_ef2_next", None)
            if nxt is not None:         # 11-30 auto ef2: a choice measured on an earlier batch takes effect one batch later
                self._ef2_next = None
                if nxt != int(self.cache.ef2):
                    self.events.append({"t": int(s), "event": "ef2_set", "ef2": int(nxt), "previous": int(self.cache.ef2)})
                    self.cache.ef2 = int(nxt)
            lab = self.D.get("labels")
            deliver = self.ev is not None and getattr(a, "deliver_updates", "batch") == "request"
            if lab is not None and not deliver:     # backend labels of this batch's requests; outside the timed update cost
                self._refresh_labels(lab, s, s + a.batch)
            import time as _t
            _u0, _uc0 = _t.perf_counter(), _t.process_time()
            n_ev = self.apply_events(s)
            if n_ev:            # 11-26: cost of applying database updates (presence, cache upkeep), per batch with events
                rec = {"t": int(t), "events": int(n_ev), "s": _t.perf_counter() - _u0, "cpu_s": _t.process_time() - _uc0}
                rec.update(self._take_check())
                if getattr(a, "update_probe", True):
                    rec.update(self._update_probe())
                self.cost.setdefault("updates", []).append(rec)
            reset_frac = getattr(a, "reset_on_change", 0)
            if reset_frac and n_ev >= reset_frac * len(self.D["db"]):
                # a known large change: calibrate only on labels from now on
                self.events.append({"t": t, "event": "known_change", "n": n_ev})
                self.reset_detection()
                self.window = []
                if getattr(a, "alarm_mode", "audit") == "hold":
                    # 11-26 zero risk for a known change: serve nothing in this batch (its requests all become fresh labels of
                    # the changed database), then calibrate on post-change labels only
                    self.hold_until = t
                    # 11-27: with the debt technique, a hold is a stop: the damage count restarts (between two stops <= budget)
                    self.debt = 0.0
            # --update-every U: LRU / ogreedy admit and evict after every U requests of the
            # batch (U = 1: every request, as the timing harness's LRU and Aker do); labels, calibration
            # and drift tests stay per batch. Default: once per batch.
            # policy updates (LRU / ogreedy admission and eviction) every UE requests of the batch
            # (--update-every; default once per batch); lookups one request at a time when timed
            ev2 = getattr(a, "core_ef2_auto_every", 0)
            if getattr(a, "core_ef2_auto", 0) and ev2 and getattr(self, "ef2_max", 0) and s > a.warmup \
                    and ((s - a.warmup) // a.batch) % ev2 == 0:
                # 11-30: measured on this batch's requests against the cache they meet (as a background tuner sampling live requests
                # would; the previous batch's misses are already admitted, which would flatter the graph), applied from the next batch
                self._ef2_next = self.tune_ef2(np.unique(np.asarray(qb)), s, apply=False)
            UE = getattr(a, "update_every", 0) or len(qb)
            timed = self.timing is not None
            UL = 1 if timed else UE
            upd = method in ("lru", "ogreedy") and UE < len(qb)
            parts, pend = [], []
            self._tparts = []
            self._pool = {"hits": 0, "holders": 0, "cover": 0, "best_cov": 0.0, "single_ret": 0.0}
            step = UL if (upd or timed) else len(qb)
            Xs = None
            if deliver and (upd or timed):
                raise SystemExit("--deliver-updates request needs the default policy step (no --update-every, untimed)")
            if deliver:     # serve up to each update, apply it, then the rest: an update is in place before the next request
                due = self.ev["t"][np.searchsorted(self.ev["t"], s, side="right"):np.searchsorted(self.ev["t"], s + len(qb) - 1, side="right")]
                starts = [0] + (np.unique(due) - s).tolist()
                chunks = list(zip(starts, starts[1:] + [len(qb)]))
            else:
                chunks = [(u0, u0 + step) for u0 in range(0, len(qb), step)]
            mid_events = 0
            self._waiting = {}
            for u0, u1 in chunks:
                qs = qb[u0:u1]
                if deliver and u0:
                    mid_events += self._deliver_updates(s + u0)
                if deliver and lab is not None:
                    self._refresh_labels(lab, s + u0, s + u1)
                if timed:
                    q0 = int(qs[0])
                    if self.mini is not None and q0 in self.mini and not (s < getattr(self, "hold_until", 0)):
                        self.mini.move_to_end(q0)
                        # doc 9as: a mini-cache hit (hash lookup; its time recorded as measured, ~1 us)
                        import time as _t
                        a0 = _t.perf_counter()
                        _ = self.mini[q0]
                        dt0 = _t.perf_counter() - a0
                        T = self.timing
                        pos = s + u0 - self.a.warmup
                        if pos % T["every"] == 0:
                            T["lat"].append(dt0)
                            T["hit"].append(True)
                            T["dt"].append(dt0)
                            T["stages"].append((0.0, 0.0, 0.0, 0.0, 0.0))
                        sc, sv = np.array([1e9]), np.array([True])
                        ns = topk_present(self.D, qs[:1], self.k, key="answer")
                        self._tparts.append(np.array([True]))
                        self.cost["mini_hits"] = self.cost.get("mini_hits", 0) + 1
                    else:
                        sc, sv, ns = self._timed_lookup(q0, s + u0)
                        if self.mini is not None:
                            self._tparts.append(np.array([False]))
                            if not sv[0]:
                                self._mini_admit(q0)
                else:
                    sc, Xs, ns = cache.scores(qs, self.model)
                    sv = (sc >= self.lam if self.lam is not None and cache.n_cached() >= self.k
                          else np.zeros(len(qs), bool))
                    if getattr(a, "oracle_serve", False):           # ablation: best serve set for the batch (see oracle_serve_mask)
                        sv = oracle_serve_mask(self.y(qs, ns), self.T, self.k, cache.n_cached() >= self.k)
                    if s < getattr(self, "hold_until", 0):          # alarm, zero-risk mode: serve nothing until calibrated
                        sv = np.zeros(len(qs), bool)
                    if self.mini is not None:
                        # doc 9as: exact repeats in the mini cache are served its stored backend answer, outside the
                        # hit model; they count as hits at every cutoff (FAST_SCORE), as the main cache's fast path.
                        # Request by request, in stream order: a stored query refreshes its entry; a miss of both
                        # caches is admitted at once (its answer came from the backend), so a repeat later in the same
                        # batch can hit (the main cache only changes per batch)
                        th = np.zeros(len(qs), bool)
                        for i_, q_ in enumerate(np.asarray(qs).tolist()):
                            if q_ in self.mini:
                                th[i_] = True
                                self.mini.move_to_end(q_)
                            elif not sv[i_]:
                                self._mini_admit(q_)
                        if s < getattr(self, "hold_until", 0):      # a hold (alarm zero-risk mode, debt stop) also stops the mini cache
                            th[:] = False
                        self._tparts.append(th)
                        if th.any():
                            sc = np.where(th, 1e9, sc)
                            sv = sv | th
                            ns = np.array(ns, copy=True)
                            ns[th] = topk_present(self.D, qs[th], self.k, key="answer")
                            self.cost["mini_hits"] = self.cost.get("mini_hits", 0) + int(th.sum())
                ys = self.y(qs, ns)
                ye = ys if self.D["truth"] is self.D["answer"] else (
                    cache.served_retention(qs, ns, key="truth") if self.a.label == "served"
                    else cache.retention_exact(qs))
                parts.append((sc, sv, ys, ye, ns, Xs))
                if deliver and lab is not None:
                    self._note_waiting(qs[~sv])
                if getattr(a, "pool_stats", False):
                    self._pool_acc(qs, sv, ns)
                if upd:
                    pend.append((qs, sv, ns))
                    if sum(len(p_[0]) for p_ in pend) >= UE or u0 + len(qs) >= len(qb):
                        q_, s_, n_ = (np.concatenate([p_[i] for p_ in pend]) for i in range(3))
                        tt = s + u0 + len(qs)
                        if method == "lru":
                            self.lru_update(q_, s_, n_, tt, p_lru)
                        else:
                            self.ogreedy_update(q_, s_, n_, tt)
                        self.cal_stale = True
                        pend = []
            n_ev += mid_events
            score, serve, y, y_exact = (np.concatenate([p_[i] for p_ in parts]) for i in range(4))
            # mini-cache hits (doc 9as) do not credit the main cache's entries
            self._tmask = (np.concatenate(self._tparts) if self.mini is not None and len(self._tparts) == len(parts)
                           else np.zeros(len(qb), bool))
            near = np.concatenate([p_[4] for p_ in parts])
            if self.D["truth"] is self.D["answer"]:
                b_rec = np.ones(len(qb))
            else:
                # the backend's own recall (its top-k answer vs the exact top-k):
                # what each query would get without the cache
                ta = topk_present(self.D, qb, self.k, key="truth")
                aa = topk_present(self.D, qb, self.k, key="answer")
                b_rec = (ta[:, :, None] == aa[:, None, :]).any(axis=2).mean(axis=1)
            rate = (a.alarm_audit_rate if last_alarm is not None
                    and s - last_alarm < a.alarm_audit_span else a.audit_rate)
            target = getattr(a, "audit_target", 0)
            if target and hits_prev is not None:
                # adaptive: aim at `target` audits per batch when hits are few
                rate = float(np.clip(target / max(hits_prev, 1), rate, 1.0))
            audit = serve & (rng.random(len(qb)) < rate)
            held_now = bool(s < getattr(self, "hold_until", 0))
            B_ = self.debt_budget_now()
            if B_ > 0 and method != "static":
                # 11-27 debt technique. Each audited hit adds (T - its retention) / audit rate to the debt (an unbiased estimate of the
                # shortfall of the hits it stands for); the debt never goes below zero. In stream order: once the debt is within one
                # worst-case charge (T / minimum audit rate) of the budget, the rest of the batch is not served (those queries become
                # misses: the backend answers them and they are labeled), and the cache stops (debt_stop). So the debt never exceeds
                # the budget.
                wmax = self.T / max(a.audit_rate, 1e-9)
                d_ = self.debt
                stop_i = None
                for i_ in np.flatnonzero(audit):
                    d_ = max(0.0, d_ + (self.T - float(y[i_])) / rate)
                    if d_ > B_ - wmax:
                        stop_i = int(i_)
                        break
                if stop_i is None:
                    self.debt = d_
                else:
                    conv = serve & (np.arange(len(qb)) > stop_i)
                    serve = serve & ~conv
                    audit = audit & ~conv
                    if self.timing is not None and self.timing["every"] == 1 and conv.any():
                        # timed runs: the converted requests were timed as hits; charge them the backend's time
                        T_ = self.timing
                        base_ = len(T_["hit"]) - len(qb)
                        for i2 in np.flatnonzero(conv):
                            jj, pos_ = base_ + int(i2), s + int(i2) - a.warmup
                            if jj >= 0:
                                T_["hit"][jj] = False
                                T_["lat"][jj] = T_["dt"][jj] + self._compose_ms(pos_)
                    self.events.append({"t": int(s + stop_i), "event": "debt_stop", "debt": float(d_),
                                        "unserved_rest": int(conv.sum())})
                    self.debt_stop(t)
            hits_prev = int(serve.sum())
            if self.mini is not None:
                # mini cache upkeep: audited hits got the backend's answer too (misses were admitted at lookup)
                for q in qb[audit].tolist():
                    if q not in self.mini:
                        self._mini_admit(q)
            if getattr(a, "log_served", False):      # doc 9as: per-request hit / audit positions (stream index)
                self.served_pos.extend((s + np.flatnonzero(serve)).tolist())
                self.audit_pos.extend((s + np.flatnonzero(audit)).tolist())
            self.cost["topk"] += int((~serve).sum() + audit.sum())
            self.log.append({"t": t, "n": len(qb), "served": int(serve.sum()), "p": float(getattr(cache, "p", float("nan"))),
                             "served_retention_sum": float(y[serve].sum()),
                             "served_retention_exact_sum": float(y_exact[serve].sum()),
                             "served_backend_recall_sum": float(b_rec[serve].sum()),
                             "backend_recall_sum": float(b_rec.sum()),
                             "ret_hist": np.bincount(np.rint(y * self.k).astype(int),
                                                     minlength=self.k + 1).tolist(),
                             # 11-27: retention histogram of the served hits only, and the audited hits' retention sum (spread of
                             # served retention, for sizing the debt budget)
                             "served_ret_hist": np.bincount(np.rint(y[serve] * self.k).astype(int),
                                                            minlength=self.k + 1).tolist(),
                             "audited_retention_sum": float(y[audit].sum()),
                             "audited_served": int(audit.sum()),
                             "lambda": self.lam, "memory": cache.memory(),
                             "cached": cache.n_cached(), "entries": len(cache.entries),
                             # cumulative vectors read for the cache (ball members; shell samples, core only), doc 9as
                             "fetched": int(cache.vectors_fetched), "samp_fetched": int(getattr(cache, "samp_fetched", 0)),
                             "samp_new": int(getattr(cache, "samp_new", 0)),
                             "events": n_ev, "audit_rate": rate,
                             "held": held_now,
                             "debt": float(getattr(self, "debt", 0.0)), "aim": float(self.cal_target())})
            if getattr(a, "fingerprint", False):
                self.log[-1]["fp"] = self._fingerprint(parts)
            if getattr(a, "pool_stats", False):
                self.log[-1].update({f"pool_{k_}": v_ for k_, v_ in self._pool.items()})
            if "initial" in self.D:
                # queries whose current exact top-k contains inserted vectors
                aff = (~self.D["initial"][topk_present(self.D, qb, self.k,
                                                         key="truth")]).any(axis=1)
                self.log[-1].update(aff_n=int(aff.sum()), aff_served=int((aff & serve).sum()),
                                    aff_ret_sum=float(y[aff & serve].sum()))
            if method != "static":
                # labels: every miss (free) and audited hits (weight 1 / rate);
                # serve-time (score, retention) pairs, i.e. against the cache
                # in force before this batch's updates
                lab = np.ones(len(qb), bool) if a.oracle_cal else (~serve | audit)
                if method == "ogreedy" and getattr(a, "og_split", False):
                    # misses of build-half queries score ogreedy's candidates: not calibration
                    lab &= serve | ~og_build_half(qb)
                wt = np.where(serve & (not a.oracle_cal), 1 / rate, 1.0)
                # the window is used only to build caches (greedy rebuilds)
                self.cal.append((t, score[lab], y[lab], wt[lab], qb[lab])
                                + ((np.vstack([p_[5] for p_ in parts])[lab],) if self.refit_mode != "none" else ()))
                self.ref.append((t, score))
                self.audits.append((t, y[audit], np.full(int(audit.sum()), 1 / rate)))
                self.window = (self.window + [(int(q), bool(v), bool(u), rate)
                                              for q, v, u in zip(qb, serve, audit)])[-a.window:]
                if upd:
                    pass                                    # applied per U requests above
                elif method == "lru":
                    self.lru_update(qb, serve, near, t, p_lru)
                    self.cal_stale = True
                elif method == "ogreedy":
                    self._bt = (np.asarray(qb), np.asarray(serve, bool), np.asarray(audit, bool), np.asarray(score))
                    self.ogreedy_update(qb, serve, near, t)
                    if deliver and lab is not None:
                        self._close_waiting()
                    self.cal_stale = True
                    if self._ex is not None:
                        self.log[-1].update(self._ex)
                        self._ex = None
                kind = self.detect(t)
                if kind:
                    self.events.append({"t": t, "event": "alarm", "kind": kind})
                    if method == "ogreedy":
                        self._og_alarm(t)
                    else:
                        self.reset_detection()
                    self.window = []
                    last_alarm = last_check = t
                    pending = [t + d for d in a.alarm_checks]
                elif a.response == "rebuild" and method == "greedy" and (
                        (pending and t >= pending[0])
                        or (a.check_every and t - last_check >= a.check_every)):
                    while pending and t >= pending[0]:
                        pending.pop(0)
                    self.try_rebuild(t)
                    last_check = t
                import time as _t
                _c0, _cc0 = _t.perf_counter(), _t.process_time()
                self.calibrate(t)
                if getattr(a, "abstain_restart", False) and self.abstain_restart(
                        t, self.log[-1]["lambda"] is None and not serve.any()):
                    self.calibrate(t)
                    self.log[-1]["abstain_restart"] = True
                self.log[-1]["n_eff"] = self.neff
                self.log[-1]["lambda_next"] = self.lam
                if getattr(a, "cutoff_diag", False):
                    self.log[-1]["cutoff_diag"] = getattr(self, "_cutoff_diag", None)
                self.cost.setdefault("calib_s", []).append(_t.perf_counter() - _c0)
                self.cost.setdefault("calib_cpu_s", []).append(_t.process_time() - _cc0)      # 11-27: CPU seconds (immune to pauses)
                if getattr(a, "og_dump", None) and self.cal:      # doc 9aw diagnostics: calibration composition
                    cs_ = np.concatenate([c[1] for c in self.cal]); cw_ = np.concatenate([c[3] for c in self.cal])
                    self.log[-1].update(cal_w=float(cw_.sum()), cal_fast_w=float(cw_[cs_ >= 1e8].sum()),
                                        fast_served=int((score[serve] >= 1e8).sum()))
                    Path(a.og_dump).mkdir(parents=True, exist_ok=True)
                    np.savez(Path(a.og_dump) / f"s{t}.npz", ent_c=np.array(list(cache.entries), np.int64),
                             ent_k=np.array(list(cache.entries.values()), np.int64))
            if (s - a.warmup) // a.batch % 10 == 0:
                done = self.log[-1]
                logger.info(f"{method} t={t}: served {done['served'] / done['n']:.3f} "
                            f"ret {done['served_retention_sum'] / max(done['served'], 1):.3f} "
                            f"lambda {self.lam} entries {len(cache.entries)} mem {done['memory']:.0f}")
        res = {"method": method, "args": vars(a), "log": self.log, "events": self.events,
               "og_log": self.og_log, "og_fresh_log": self.og_fresh_log, "og_phi_log": self.og_phi_log,
               "cost": dict(self.cost, vectors_fetched=cache.vectors_fetched,
                            warmup_topR=a.warmup, short_rows=self.D["short"][0])}
        if getattr(a, "log_served", False):
            res["served_pos"], res["audit_pos"] = self.served_pos, self.audit_pos
        if self.timing is not None:
            T = self.timing
            lat, hit = np.array(T["lat"]) * 1e3, np.array(T["hit"], dtype=bool)
            st = np.array(T["stages"]) * 1e3 if T["stages"] else np.zeros((0, 5))
            summ = lambda v: None if not len(v) else {"mean_ms": float(np.mean(v)), "p50_ms": float(np.median(v)),
                                                      "p99_ms": float(np.percentile(v, 99)), "n": int(len(v))}
            res["timing"] = {"every": T["every"], "n_timed": int(len(lat)), "hit_rate_timed": float(hit.mean()) if len(hit) else None,
                             "cache": dict(summ(lat) or {}, hits_ms=summ(lat[hit]), misses_ms=summ(lat[~hit])),
                             "stage_ms": dict(zip(("knn", "balls", "shell", "model", "serve"),
                                                  map(float, st.mean(axis=0)))) if len(st) else None,
                             # 11-26: the same split by outcome (the mini cache's hits have all-zero stages and are counted in "hit")
                             "stage_ms_hit": dict(zip(("knn", "balls", "shell", "model", "serve"), map(float, st[hit].mean(axis=0))))
                             if len(st) and hit.any() else None,
                             "stage_ms_miss": dict(zip(("knn", "balls", "shell", "model", "serve"), map(float, st[~hit].mean(axis=0))))
                             if len(st) and (~hit).any() else None,
                             "lat_ms": lat.tolist(), "hit": hit.tolist(), "dt_ms": (np.array(T["dt"]) * 1e3).tolist(),
                             "ef1": self.cache.ef1, "ef2": self.cache.ef2}
            if "served_hits" in T:            # 11-28 certified serving: hits served from one covering ball (the rest: stage 2)
                res["timing"].update(cert_hits=int(T["cert_hits"]), served_hits=int(T["served_hits"]))
        return res


#-------------------------------------------------------------------------------


def load(prep, args):
    meta_path = Path(prep) / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"kind": "esci"}
    if meta["kind"] == "trace":
        from simulations.approximate_hits.run_e2e_oracle_trace import load_base_f32
        # 11-28 scaling past 10M (scale_big_prep.py): a longer base of the same data (base_file, float32, memory-mapped)
        db = np.load(meta["base_file"], mmap_mode="r") if meta.get("base_file") else load_base_f32(meta["trace"])
        if meta.get("n_db_prefix"):          # 11-28 dataset scaling: the first N vectors of the base (scale_prep.py)
            db = db[:int(meta["n_db_prefix"])]
        q = np.load(Path(prep) / "q.npy").astype(np.float32)
        native = meta.get("native_bytes")
        if native is None:
            try:
                from simulations.approximate_hits.run_e2e_oracle_trace import AKER, WORKLOADS
                native = min(np.load(AKER / WORKLOADS[meta["trace"]]["base"], mmap_mode="r").dtype.itemsize, 4)
            except (KeyError, OSError, ValueError):
                native = 4
    else:
        native = 4
        db = np.load(ESCI / f"esci_db{meta.get('n_db', args.n_db)}_s42.npy").astype(np.float32)
        q = np.load(ESCI / "esci_queries.npy").astype(np.float32)
    topf = Path(prep) / f"top{args.R}.npy"
    # doc 9aq: a shell depth R below the stored 500 uses the first R columns of top500.npy
    top = np.load(topf) if topf.exists() else np.load(Path(prep) / "top500.npy", mmap_mode="r")[:, :args.R].copy()
    draw = np.random.default_rng(1).random(len(db))
    streams = np.load(Path(prep) / "streams.npz")
    D = {"db": db, "q": q, "top": top, "draw": draw, "native_bytes": native}
    kind = getattr(args, "data_change", "none")
    if kind != "none":
        # changing database (online_prepare_data.py): union ranking (merged
        # with an initial-database ranking for flagged queries), initial
        # presence, insert / delete schedule
        topU = np.load(Path(prep) / "topU1000.npy")
        extra = np.load(Path(prep) / f"rank_extra_{kind}.npz")
        width = extra["rows"].shape[1] if len(extra["flagged"]) else topU.shape[1]
        rank = np.full((len(q), width), -1, dtype=np.int32)
        rank[:, :topU.shape[1]] = topU
        if len(extra["flagged"]):
            rank[extra["flagged"]] = extra["rows"]
        dc = np.load(Path(prep) / f"data_{kind}.npz")
        n = len(dc["ins_ids"])
        if args.schedule == "burst":
            t_ins = t_del = np.full(n, int(dc["burst_at"]))
        else:
            t_ins, t_del = dc["ins_t"], dc["del_t"]
        t = np.r_[t_ins, t_del]
        order = np.argsort(t, kind="stable")
        D.update(rank=rank, present=dc["initial"].copy(), top=rank, initial=dc["initial"],
                 events={"t": t[order], "id": np.r_[dc["ins_ids"], dc["del_ids"]][order],
                         "insert": np.r_[np.ones(n, bool), np.zeros(n, bool)][order]})
    recall = getattr(args, "backend_recall", 1.0)
    if recall < 1.0:
        # approximate backend: its answers miss each vector independently
        # per query; replacements come from deeper ranks, so rows must be
        # deeper than R (the union ranking, 1000 wide)
        if kind == "none":
            wide = Path(prep) / "topU1000.npy"
            if not wide.exists():
                raise SystemExit(f"{wide} needed for --backend-recall < 1 "
                                 "(online_prepare_data.py computes it)")
            D["rank"] = np.load(wide)
        D["truth"] = D["rank"]
        D["rank"] = D["top"] = D["answer"] = approximate_rows(D["truth"], recall,
                                                             args.backend_seed)
        D["backend_recall_measured"] = {
            f"at_{k}": measured_recall(D["truth"], D["rank"], k) for k in (args.k, args.R)}
    bfile = getattr(args, "backend_file", None)
    blabels = getattr(args, "backend_stream_labels", None)
    if blabels:
        if kind == "none":
            raise SystemExit("--backend-stream-labels needs a changing database (--data-change)")
        from simulations.approximate_hits.backend_states import RequestLabels
        lab = RequestLabels(blabels)
        lab.check_stream(streams[args.stream])
        D["truth"] = D["rank"]          # the exact union ranking, for evaluation only
        D["labels"] = lab
        D["answer"], D["rank"] = lab.initial_rows(len(D["q"]))
        D["top"] = D["rank"]
        D["backend_recall_measured"] = dict(lab.meta.get("recall", {}), requests=int(lab.meta["n"]))
    elif bfile:
        # a real index (eval_real_backend.py): its deep lists and top-k
        # answers at the tuned search effort for --backend-target
        if kind != "none":
            raise SystemExit("real-index backends support a fixed database only")
        z = np.load(bfile)
        # exact truth: the union ranking where it exists (ESCI, SPACEV preps), else the prep's own
        # exact top-R (TriviaQA, MedRAG: only top500.npy; the truth needs only top-k)
        wide = Path(prep) / "topU1000.npy"
        D["truth"] = np.load(wide) if wide.exists() else (
            np.load(Path(prep) / f"top{args.R}.npy") if (Path(prep) / f"top{args.R}.npy").exists()
            else D["top"])                       # doc 9aq: top500.npy sliced to R (the truth needs only the top-k)
        D["rank"] = D["top"] = z[f"deep_{args.backend_target}"]
        D["answer"] = z[f"answer_{args.backend_target}"]
        D["backend_recall_measured"] = {
            f"answer_at_{args.k}": measured_recall(D["truth"], D["answer"], args.k),
            f"deep_at_{args.R}": measured_recall(D["truth"], D["rank"], args.R)}
    return D, streams


DEFAULT_PRESET = "final"


class PresetParser(argparse.ArgumentParser):
    """--preset NAME sets the parser's defaults from presets.py before the options are parsed, so every caller of
    make_parser() gets it and explicit options still win."""

    def parse_known_args(self, args=None, namespace=None):
        argv = list(sys.argv[1:] if args is None else args)
        name = DEFAULT_PRESET
        for i, tok in enumerate(argv):
            if tok == "--preset" and i + 1 < len(argv):
                name = argv[i + 1]
            elif tok.startswith("--preset="):
                name = tok.split("=", 1)[1]
        if name in PRESETS:
            self.set_defaults(**PRESETS[name])
            for act in self._actions:
                if act.dest in PRESETS[name]:
                    act.required = False
        return super().parse_known_args(argv, namespace)


def make_parser():
    """The simulator's options (also used by eval_timing_online.py's drift-handling ours, which
    runs this simulator's controller live)."""
    ap = PresetParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS) + ["none"], default=DEFAULT_PRESET,
                    help="presets.py: the options that define a design (v9 is the legacy design, none keeps the parser defaults); "
                         "options given explicitly override it")
    ap.add_argument("--prep", type=str, default="simulations/approximate_hits/results/online/esci1m")
    ap.add_argument("--og-evict", choices=["utility", "lru"], default="utility",
                    help="ogreedy: victims by credit per vector (only when below the candidate's gain "
                         "per vector) or least recently used")
    ap.add_argument("--og-kcal", action="store_true",
                    help="ogreedy: rank candidates of entry size K by phi_K x gain, phi_K = realized / "
                         "predicted hits of this run's entries of size K (no cap on K)")
    ap.add_argument("--og-fresh", action="store_true",
                    help="ogreedy: also admit fresh misses (no evidence of their own) at the K whose "
                         "hindsight value on this run (earlier misses vs later ones) is best, while it "
                         "beats the victims' credit per vector")
    # 11-26: admit into free memory is the default. A miss with no observed reuse has zero utility on the 20K-request
    # scoring window and was never admitted, even into empty memory; LRU admits every miss. Test (results/lru_dive): SPACEV Zipf 0.6
    # 10% 32.8 -> 46.6%, LAION-Prompts 10% 58.3 -> 72.5%, retention unchanged. --og-admit-all 0 gives the earlier behavior.
    ap.add_argument("--og-admit-all", type=int, default=20,
                    help="ogreedy: also admit every new miss not chosen by greedy, as an entry of this K (0 = off); "
                         "see --og-admit-noevict")
    ap.add_argument("--og-admit-noevict", action=argparse.BooleanOptionalAction, default=True,
                    help="with --og-admit-all: admit the extra misses only while there is free memory (default); "
                         "--no-og-admit-noevict also evicts least recently used entries for room")
    # (11-24): continuous greedy scores candidates and incumbents the same way, on the same queries. These three
    # are the default; --no-og-marginal --no-og-score-all --no-og-cand-audits give the earlier algorithm (candidates scored on
    # past misses only, incumbents by attributed credit x oracle-to-served scale, candidates from misses only)
    ap.add_argument("--og-marginal", action=argparse.BooleanOptionalAction, default=False,
                    help="ogreedy: value incumbents by their marginal loss (oracle hits lost if evicted, per freed vector) on the same "
                         "scoring population and with the same measure as a candidate's marginal gain per new vector")
    ap.add_argument("--og-score-all", action=argparse.BooleanOptionalAction, default=False,
                    help="ogreedy: score on the labeled queries of the earlier batches (those 1,000-21,000 requests back): misses "
                         "(weight 1) and audited hits (weight 1 / audit rate), instead of misses only")
    ap.add_argument("--og-cand-audits", action=argparse.BooleanOptionalAction, default=True,
                    help="ogreedy: candidates from the last batch's misses and audited hits (their search already ran)")
    ap.add_argument("--og-repop", choices=["exchange", "rebuild", "patch"], default="exchange",
                    help="ogreedy (doc 9aw): exchange = the per-batch exchange of the last batch's candidates scored on the "
                         "1K-21K window; rebuild = reselect the whole cache from empty each batch on an adaptive window, "
                         "random candidate / scoring split; patch = same window and split, local gain / loss exchange from "
                         "the current cache")
    ap.add_argument("--og-eps", type=float, default=0.05,
                    help="--og-repop rebuild | patch: window = fewest recent batches whose scoring side estimates the current "
                         "cache's oracle hit rate within +- eps (normal approximation, confidence 1 - delta)")
    ap.add_argument("--og-size", choices=["fixed", "rule", "grow"], default="fixed",
                    help="--og-repop rebuild | patch: window sizing. fixed = the last --og-window requests (default: "
                         "--cal-span, the calibration window); rule = the confidence rule (--og-eps) on the scoring "
                         "side; grow = validated growth (_repop_grow): double the window while the selected cache beats the "
                         "previous one on held-out recent requests with significance")
    ap.add_argument("--og-resize-every", type=int, default=5,
                    help="--og-size grow: re-size the window every this many repopulations (the window slides in between)")
    ap.add_argument("--og-cand-window", type=int, default=0,
                    help="--og-repop diagnostic: candidate window in requests apart from the scoring window (0: the same; "
                         "-1: the confidence rule's window)")
    ap.add_argument("--og-score-src", choices=["window", "window-exact", "fresh"], default="window",
                    help="--og-repop diagnostic (doc 9aw): scoring set = the window's labeled scoring side (window); every "
                         "scoring-side request exactly labeled, weight 1 (window-exact); an independent exact sample of later "
                         "requests (fresh: --og-fresh-w requests starting --og-fresh-gap after the batch)")
    ap.add_argument("--og-fresh-gap", type=int, default=10000)
    ap.add_argument("--og-fresh-w", type=int, default=10000)
    ap.add_argument("--og-dump", default=None, help="diagnostics: dump each repopulation (cache, events, scoring set) here")
    ap.add_argument("--alarm-mode", choices=["audit", "hold"], default="audit",
                    help="continuous greedy after an alarm (doc 9aw): audit = serve at the old lambda with every hit audited for one "
                         "batch; hold = serve nothing for one batch, then calibrate on the post-alarm labels")
    ap.add_argument("--og-every", type=int, default=0,
                    help="exchange only every this many requests (0: every batch), on a random candidate / scoring split of the window")
    ap.add_argument("--og-credit-mode", choices=["full", "split", "prop"], default="split",
                    help="legacy exchange (--no-og-marginal): an entry's served credit counts every served answer vector it holds "
                         "in full (full), the vector's credit is divided equally among the entries holding it (split), or each served hit's "
                         "credit is divided among the entries by how many of its answer vectors each holds (prop)")
    ap.add_argument("--og-diag", action="store_true",
                    help="11-27 diagnostic: log per batch who leaves / comes in (K, shared share, credit per owned vector) in og_log")
    ap.add_argument("--og-credit-age", action=argparse.BooleanOptionalAction, default=True,
                    help="11-27 legacy exchange: an entry cached for less than the window is valued by the credit it earned plus its "
                         "admission-time predicted gain for the part of the window it was not cached (age bias of credit). "
                         "Default since 11-27; --no-og-credit-age gives the earlier behavior")
    ap.add_argument("--og-evict-tiebreak", action=argparse.BooleanOptionalAction, default=False,
                    help="marginal exchange: break ties in hit loss per freed vector by the freed vectors' weighted top-k "
                         "coverage of the scoring requests (the add side's secondary key)")
    ap.add_argument("--og-foresight", choices=["none", "add", "evict", "both"], default="none",
                    help="legacy exchange, headroom diagnostic (doc 9aw): score candidates (add), incumbents (evict) or both by "
                         "FUTURE served hits (next --og-foresight-w requests, real hit model at the current lambda)")
    ap.add_argument("--og-foresight-w", type=int, default=2000)
    ap.add_argument("--og-foresight-top", type=int, default=200)
    ap.add_argument("--og-freeze-after", type=int, default=0,
                    help="--og-repop diagnostic: no repopulation after this request (0: never frozen)")
    ap.add_argument("--og-cand-share", type=float, default=0.5,
                    help="--og-repop rebuild | patch: share of requests on the candidate side (the rest score)")
    ap.add_argument("--og-window", type=int, default=0,
                    help="--og-repop rebuild | patch, --og-size fixed: the window in requests (whole batches; 0: --cal-span)")
    ap.add_argument("--og-split", action="store_true",
                    help="ogreedy: misses of a fixed half of the queries score candidates, the other "
                         "half calibrates (use with --cal-labels maintained: calibration pairs "
                         "re-scored against the current cache every batch)")
    ap.add_argument("--og-sample", type=float, default=1.0,
                    help="ogreedy: share of the new misses that become candidates (get the deep top-R search), doc 9aq")
    ap.add_argument("--og-trigger-m", type=int, default=0,
                    help="ogreedy: a miss is a candidate only if >= this many ids of its answer occur in the answer of another "
                         "distinct recent miss (0 = off), doc 9aq")
    ap.add_argument("--og-trigger-window", type=int, default=2000, help="requests the trigger looks back over")
    ap.add_argument("--lru-admit-p", type=float, default=1.0, help="lru: probability a miss is admitted (doc 9aq)")
    ap.add_argument("--mini-cache-share", type=float, default=0.0,
                    help="ogreedy: share of the budget for the mini cache (query -> the backend's top-k result vectors, "
                         "LRU, k vectors per entry), checked before the main cache, doc 9as; 0 = off")
    ap.add_argument("--og-recent-share", type=float, default=0.0,
                    help="ogreedy: share of the budget for a recency segment of misses' top-k answers (shallow K = k "
                         "entries, no deep search, LRU), doc 9ar; 0 = off")
    ap.add_argument("--og-span", type=int, default=0,
                    help="ogreedy: requests whose misses score candidates and whose hits credit entries "
                         "(0 = --cal-span)")
    ap.add_argument("--method", choices=["static", "greedy", "lru", "ogreedy", "aker", "qvcache"],
                    required=True)
    ap.add_argument("--detect", nargs="*", choices=["score", "retention", "hitrate"],
                    default=["score", "retention", "hitrate"],
                    help="drift tests (give the flag with no values for none)")
    ap.add_argument("--response", choices=["recal", "rebuild"], default="rebuild",
                    help="after an alarm: recalibrate only, or also shadow-rebuild "
                         "(greedy only; lru always recalibrates only)")
    ap.add_argument("--oracle-cal", action="store_true",
                    help="reference: every query is labeled for calibration at no cost")
    ap.add_argument("--stream", choices=["random", "shift", "trace", "multishift", "unservable", "shiftA", "shiftB"],
                    default="shift")
    ap.add_argument("--data-change", choices=["none", "churn", "drift", "targeted", "outside", "shell"], default="none",
                    help="database inserts / deletes (online_prepare_data.py)")
    ap.add_argument("--schedule", choices=["gradual", "burst"], default="gradual")
    ap.add_argument("--backend-recall", type=float, default=1.0,
                    help="simulated approximate backend: recall of its answers (1 = exact); "
                         "labels and caches use its answers, truth is logged separately")
    ap.add_argument("--backend-seed", type=int, default=123)
    ap.add_argument("--backend-file", type=str, default=None,
                    help="real-index answers (results/backends/<prep>/<index>.npz)")
    ap.add_argument("--deliver-updates", choices=["batch", "request"], default="batch",
                    help="batch: updates reach the cache at each batch start; request: also before the first request after "
                         "an update scheduled inside the batch (a batch is served in pieces)")
    ap.add_argument("--backend-stream-labels", type=str, default=None,
                    help="with --data-change: folder of per-request labels of the combined static + dynamic DiskANN backend "
                         "(backend_states.py)")
    ap.add_argument("--backend-target", type=str, default="0.95",
                    help="which tuned recall target of --backend-file to use")
    ap.add_argument("--no-maintain", action="store_true",
                    help="no cache upkeep on inserts (balls go stale; deletes still leave)")
    ap.add_argument("--cal-labels", choices=["serve", "maintained"], default="serve",
                    help="calibration pairs as measured at serve time, or kept current")
    ap.add_argument("--maintain-every", type=int, default=5,
                    help="refresh maintained calibration labels every this many batches "
                         "(and right after a rebuild)")
    ap.add_argument("--reset-on-change", type=float, default=0.0,
                    help="reset calibration when one batch changes >= this share of the "
                         "database (0 = never)")
    ap.add_argument("--alarm-level", type=float, default=None,
                    help="fixed per-check false-alarm level (default: delta_alarm "
                         "spread over checks, no accumulation)")
    ap.add_argument("--debt-budget", type=float, default=0.0,
                    help="11-27 debt technique: budget of measured shortfall (sum over audited hits of (T - retention) / audit rate) "
                         "before the cache stops serving, recalibrates on fresh queries and restarts (0 = off)")
    ap.add_argument("--debt-auto", action=argparse.BooleanOptionalAction, default=False,
                    help="11-28 noise-scaled budget: the debt is a CUSUM; its stop level is set so that a cache whose hits meet the target "
                         "stops needlessly once per --debt-arl audited hits, from the mean and spread of the retention of would-be hits in "
                         "the calibration labels (measured after the warm-up and again after each stop; --debt-budget until then)")
    ap.add_argument("--debt-auto-rule", choices=["cusum", "var"], default="cusum",
                    help="11-28 --debt-auto: cusum = Siegmund ARL from the measured margin and spread; var = --debt-budget scaled by the "
                         "variance of hit retention relative to --debt-ref-sd (no margin estimate)")
    ap.add_argument("--debt-ref-sd", type=float, default=0.15,
                    help="--debt-auto-rule var: the spread of hit retention (calibration labels at the warm-up) at which the budget is "
                         "--debt-budget (a typical k = 10 cell)")
    ap.add_argument("--debt-arl", type=float, default=3.1e5,
                    help="--debt-auto: audited hits between needless stops; 3.1e5 gives the median k = 10 headline cell its budget of 60")
    ap.add_argument("--debt-max-aim", type=float, default=0.99,
                    help="debt technique: the retention target calibration aims at when the debt reaches the budget")
    ap.add_argument("--update-probe", action=argparse.BooleanOptionalAction, default=True,
                    help="11-27: per batch with inserts, time the real cache's search for affected entries (distance from every "
                         "inserted vector to every entry center, brute force; cost['updates'] probe_*). Timing only, no effect on results")
    ap.add_argument("--freeze-lambda-at", type=int, default=0,
                    help="reference runs: stop recalibrating lambda after this request (0 = never, -1 = after the warm-up)")
    ap.add_argument("--uncalibrated", action=argparse.BooleanOptionalAction, default=False,
                    help="ablation, no calibration: lambda is the score of predicted recall T (serve when the predicted recall is at least T)")
    ap.add_argument("--abstain-restart", action=argparse.BooleanOptionalAction, default=False,
                    help="when the cutoff has been undefined for a whole calibration window, zero the debt and recalibrate on the "
                         "window's labels (a stop for calibration purposes; the cache keeps its contents)")
    ap.add_argument("--core-seq-build", action=argparse.BooleanOptionalAction, default=False,
                    help="build the core's graph sequentially (the parallel builds make runs differ from each other); slower builds")
    ap.add_argument("--fingerprint", action=argparse.BooleanOptionalAction, default=False,
                    help="log short hashes of each batch's scores, features, answers, model and entries (logging only)")
    ap.add_argument("--cutoff-diag", action=argparse.BooleanOptionalAction, default=True,
                    help="log in every batch entry why lambda is defined or not (logging only; changes no decision)")
    ap.add_argument("--oracle-serve", action=argparse.BooleanOptionalAction, default=False,
                    help="ablation: serve the largest set of queries, best true recall first, whose mean recall is at least T")
    ap.add_argument("--audit-target", type=int, default=30,
                    help="raise the audit rate to aim at this many audits per batch "
                         "(0 = fixed rate)")
    ap.add_argument("--n-db", type=int, default=1000000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--start", choices=["fit", "none"], default="fit",
                    help="calibration walk: start at the fit split's most certifiable threshold "
                         "(default since 11-12, doc 9p), or at the strictest")
    ap.add_argument("--label", choices=["served", "cached"], default="served",
                    help="retention label: overlap of the served answer with the backend's top-k, or the "
                         "share of the backend's top-k that is cached (the same with an exact backend)")
    ap.add_argument("--budget", type=float, default=0.1, help="memory, fraction of database")
    ap.add_argument("--f", type=float, default=0.85, help="share of budget for the cache")
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=None,
                    help="warm-up requests (default: min(20000, a fifth of the full stream); 11-13: MedRAG-Zipf has 10k)")
    ap.add_argument("--audit-rate", type=float, default=0.1, help="share of hits audited")
    ap.add_argument("--cal-span", type=int, default=20000,
                    help="calibrate on the labeled queries among the last this many queries")
    ap.add_argument("--cal-share", type=float, default=0.2,
                    help="share of the window held out at a rebuild to calibrate the new cache")
    ap.add_argument("--window", type=int, default=30000,
                    help="recent queries (since the last alarm) used to build a cache")
    ap.add_argument("--cand-share", type=float, default=0.2,
                    help="share of the building queries proposing candidates")
    ap.add_argument("--drift-queries", type=int, default=2000,
                    help="recent queries in the score and hit-rate tests")
    ap.add_argument("--min-ref", type=int, default=1000,
                    help="reference queries needed before the score and hit-rate tests run")
    ap.add_argument("--min-window", type=int, default=5000,
                    help="queries needed in the window before a shadow rebuild check")
    ap.add_argument("--alarm-checks", type=int, nargs="*", default=[5000, 15000, 30000],
                    help="shadow rebuild checks this many queries after an alarm")
    ap.add_argument("--check-every", type=int, default=0,
                    help="also a shadow rebuild check every this many queries (0 = never)")
    ap.add_argument("--gain", type=float, default=0.1)
    ap.add_argument("--delta-alarm", type=float, default=0.05)
    ap.add_argument("--warm-split", type=float, nargs=4, default=None, metavar=("CAND", "SCORE", "FIT", "CAL"),
                    help="shares of the warm-up used for candidate queries / scoring queries / model "
                         "fit / calibration (default: .2 .4 .2 .2)")
    ap.add_argument("--oracle-score", type=int, nargs=2, default=None, metavar=("START", "END"),
                    help="ORACLE probe: the warm-up cache is chosen by greedy on the requests "
                         "stream[START:END] (later than the warm-up); candidates are 60%% of the warm-up")
    ap.add_argument("--max-ball-k", type=int, default=50,
                    help="largest ball size K greedy may choose (sizes are 10 20 50 100 200 500)")
    ap.add_argument("--shell-p-cap", type=float, default=1.0,
                    help="11-27: largest shell sampling rate (core cache). With PQ shells p would reach 1 and the intruder count scan "
                         "every shell vector of the 10 best-fitting entries; a cap trades estimate noise for decide time")
    ap.add_argument("--ball-k-scale", action=argparse.BooleanOptionalAction, default=False,
                    help="11-27 vary k: ball sizes k x (1, 2, 5, 10, 20, 50), at most 500, instead of 10 20 50 100 200 500")
    ap.add_argument("--ball-k-series", action=argparse.BooleanOptionalAction, default=False,
                    help="11-28 vary k: ball sizes the 1-2-5 series from k up to 500 (k = 1: 1 2 5 ... 500; k = 10: the default sizes); "
                         "overrides --ball-k-scale")
    ap.add_argument("--c-max", type=int, default=3000)
    ap.add_argument("--s-max", type=int, default=25000)
    ap.add_argument("--k-lru", type=int, default=50)
    ap.add_argument("--cache-impl", choices=["python", "core"], default="python",
                    help="core: the cache's request path in the C++ core (core_cache.CoreCache; Python 3.11 / "
                         ".venv-core; doc 9ah); python: online_sim.Cache (arrays rebuilt after every change)")
    ap.add_argument("--core-threads", type=int, default=8, help="--cache-impl core: threads of batch lookups")
    ap.add_argument("--core-ef1", type=int, default=0,
                    help="--cache-impl core: stage-1 search list over the cached vectors (0: exact scan, headline)")
    ap.add_argument("--core-ef2", type=int, default=0, help="--cache-impl core: stage-2 (served points) search list")
    ap.add_argument("--core-ef2-auto", type=float, default=0.0,
                    help="11-30 automatic stage-2 search list: with --core-ef2 > 0, the smallest ef2 on a ladder (16 ... --core-ef2) whose "
                         "answers overlap the exact top-k over the cached vectors on at least this share of results (e.g. 0.99), "
                         "measured on --core-ef2-auto-n requests: in the warm-up before any label is computed, then every "
                         "--core-ef2-auto-every batches on the last batch's requests (0 = off)")
    ap.add_argument("--core-ef2-auto-n", type=int, default=200)
    ap.add_argument("--core-ef2-auto-every", type=int, default=10, help="batches between re-tunings (0: the warm-up only)")
    ap.add_argument("--core-ball-mode", choices=["fit", "fit-m", "near", "near-scan"], default="fit",
                    help="--cache-impl core (doc 9ai): fit = best-fitting balls over every entry; fit-m = best fit among "
                         "the --core-ball-m nearest centers; near = the nearest centers (3 for the score, the shell scope "
                         "for the intruder count); a graph over the centers at search list --core-ball-ef")
    ap.add_argument("--core-ball-m", type=int, default=64)
    ap.add_argument("--core-ball-ef", type=int, default=64)
    ap.add_argument("--core-ball-scan-below", type=int, default=1000,
                    help="near: caches of at most this many entries are scanned (the graph pays off above ~1,000 "
                         "entries at 769-d); speed only")
    ap.add_argument("--core-repeat-fast", action="store_true",
                    help="exact-repeat fast path: a request equal to a cached entry's center is served that entry's "
                         "own top-k, skipping the hit path (doc 9ak)")
    ap.add_argument("--core-serve-cert", action=argparse.BooleanOptionalAction, default=False,
                    help="11-28 core: certified serving: a hit whose best-fitting entry covers the query's k-NN radius (fit < 1) is served "
                         "the exact k nearest among that entry's members (at most K vectors scanned); other hits take stage 2")
    ap.add_argument("--core-serve-balls", type=int, default=0,
                    help="core: serve a hit from the k nearest among the members of the n best-fitting entries "
                         "(exact scan) instead of a stage-2 search over the whole cache (doc 9an)")
    ap.add_argument("--shell-range", choices=["minmax", "robust"], default="minmax",
                    help="core: 4-bit code range per dimension, min / max or 1st / 99th percentile (doc 9al)")
    ap.add_argument("--core-insert-ef", type=int, default=40,
                    help="efConstruction of incremental graph inserts (bulk builds use 200; doc 9al)")
    ap.add_argument("--core-pq-dir", type=str, default=None,
                    help="--core-shell-code pq: the DiskANN index folder whose in-memory PQ codes the shell uses (doc 9au)")
    ap.add_argument("--core-shell-code", choices=["sq", "rabitq", "pq"], default="sq",
                    help="shell sample codes in the core: b-bit scalar quantization (4 bits: packed) or 1-bit RaBitQ "
                         "(doc 9ak; memory still charged at --bits)")
    ap.add_argument("--miss-fetch", choices=["auto", "sync", "background"], default="auto",
                    help="how a miss gets its deep list, for the modeled latency and backend work (miss_fetch.py); "
                         "hit decisions and hit rates do not depend on it")
    ap.add_argument("--timing-compose", default=None,
                    help="timing (doc 9ah): DiskANN-alone latency (s) of every --timing-every-th request after the "
                         "warm-up (eval_timing_backend.py backend_s<every>_lat.npy); each request's core lookup is "
                         "timed and a miss charged its DiskANN latency; needs --cache-impl core")
    ap.add_argument("--timing-every", type=int, default=50)
    ap.add_argument("--timing-compose-every", type=int, default=0,
                    help="spacing of the requests --timing-compose was measured on (0: --timing-every); with --timing-every 1 and a "
                         "compose array of every 50th request, 50: a miss takes the entry of its block of 50 requests")
    ap.add_argument("--aker-real", action="store_true", help="--method aker: the real Aker library (doc 9ah)")
    ap.add_argument("--qv-graph", action="store_true",
                    help="--method qvcache --cache-impl core: search the mini-indexes' graphs (hnswlib) instead of "
                         "an exact scan, without timing (headline runs, doc 9ai)")
    ap.add_argument("--pool-stats", action="store_true",
                    help="log per batch, over the hits: entries holding served vectors, greedy cover size, the best "
                         "entry's share of the served top-k, the best single-entry retention (doc 9ai)")
    ap.add_argument("--aker-real-delta", type=int, default=5)
    ap.add_argument("--aker-real-at", type=float, default=0.9)
    ap.add_argument("--aker-real-al", type=float, default=1.1)
    ap.add_argument("--aker-real-prox", type=float, default=None)
    ap.add_argument("--aker-real-pool-frac", type=float, default=None, help="Aker pool slots as a share of the database (byte budget)")
    ap.add_argument("--update-every", type=int, default=0,
                    help="lru / ogreedy: admit and evict after every this many requests (1 = every request; "
                         "0 = once per --batch); calibration and drift tests stay per batch")
    ap.add_argument("--aker-alpha-l", type=float, default=1.1)
    ap.add_argument("--aker-alpha-t", type=float, default=0.25)
    ap.add_argument("--aker-tau-init", type=float, default=0.25)
    ap.add_argument("--aker-cap", type=float, default=1.0)
    ap.add_argument("--aker-reserve", type=int, default=0,
                    help="extra neighbors stored per entry for deletes (paper: 0; 10 / 30 "
                         "in its refresh test)")
    ap.add_argument("--aker-risk", type=float, default=0.3,
                    help="risk threshold that triggers slow-path refresh of inserts")
    ap.add_argument("--aker-batch", type=int, default=16,
                    help="insert log records checked per slow-path step")
    ap.add_argument("--qv-deletes", choices=["keep", "remove"], default="keep",
                    help="QVCache on deletes: keep (as published) or remove from the cache")
    ap.add_argument("--qv-mini", type=int, default=4)
    ap.add_argument("--qv-D", type=float, default=0.075, help="QVCache deviation factor")
    ap.add_argument("--qv-alpha", type=float, default=0.9)
    ap.add_argument("--qv-dims", type=int, default=16)
    ap.add_argument("--qv-buckets", type=int, default=8)
    ap.add_argument("--alarm-audit-rate", type=float, default=None,
                    help="audit rate for --alarm-audit-span queries after an alarm")
    ap.add_argument("--alarm-audit-span", type=int, default=10000)
    ap.add_argument("--shell-scope", choices=["all", "balls", "indexed"], default="all",
                    help="intruder count over the whole shell sample, or only the shells "
                         "of the 3 best-fitting balls; indexed = the same count as all through an IVF index (core, PQ shells)")
    ap.add_argument("--shell-scan-frac", type=float, default=1.0,
                    help="with --shell-scope all (core): scan a fixed random fraction of the shell samples per lookup, count scaled by 1/fraction")
    ap.add_argument("--n-balls", type=int, default=3,
                    help="core: best-fitting balls whose offset and size are model features (2 n + 1 features)")
    ap.add_argument("--shell-balls", type=int, default=3,
                    help="with --shell-scope balls: how many best-fitting balls' shells "
                         "the intruder count covers")
    ap.add_argument("--mem-report", type=str, default=None,
                    help="write process memory snapshots (before the cache exists, after it is built, end of warm-up, end of run) "
                         "with the bytes the accounting charges, to this JSON file (round m01-memory)")
    ap.add_argument("--save-state", type=str, default=None,
                    help="save the cache state after warm-up (for eval_timing.py)")
    ap.add_argument("--tag", type=str, default="", help="suffix of the output file name")
    ap.add_argument("--log-served", action="store_true",
                    help="record the stream positions of hits and audited hits (doc 9as: offline mini-cache oracle)")
    ap.add_argument("--memory-accounting", choices=["v9", "bytes"], default="v9",
                    help="v9: the budget counts vectors (a cached vector 1, a shell sample bits / 32, nothing else); bytes: the budget is "
                         "bytes at the data's native type and the cache is charged for vectors at the pool dtype, shell samples, centers, "
                         "member lists, radii and sizes, stored answer lists, both graphs, the repeat hash and the model (accounting.py)")
    ap.add_argument("--pool-dtype", choices=["float32", "native"], default="float32",
                    help="bytes accounting: cached vectors are charged at float32, or at the data's own type (int8 for SPACEV)")
    ap.add_argument("--graph-m", type=int, default=32, help="--cache-impl core: hnswlib M of the graph over the cached vectors")
    ap.add_argument("--center-graph-m", type=int, default=16, help="--cache-impl core: hnswlib M of the graph over the entry centers")
    ap.add_argument("--model", choices=["logistic", "linear"], default="logistic",
                    help="hit model: logistic regression with soft labels, or least squares on the 7 features (prediction clipped to [0, 1])")
    ap.add_argument("--refit", type=str, default="none",
                    help="refit the model on the calibration window's labels (features kept from serve time): none | after-stop "
                         "(on the window that follows a damage-budget stop) | every:N (every N batches)")
    ap.add_argument("--min-neff", type=float, default=0.0,
                    help="calibration: thresholds whose effective sample size is below this are passed over, never failed (0 = off)")
    ap.add_argument("--delete-rule", choices=["oracle", "shrink", "refill", "requery"], default="oracle",
                    help="what a delete does to an entry: oracle = rebuild from the precomputed full ranking; shrink = keep the radius, "
                         "nothing joins; refill = promote the next id of the stored answer list; requery = refill, and a ball under "
                         "K / 2 members asks the backend again (--cache-impl core)")
    ap.add_argument("--insert-check", choices=["linear", "center-hnsw"], default="linear",
                    help="how an insert finds the entries it falls in: distance to every center, or the center graph")
    ap.add_argument("--exchange-read-cost", type=int, choices=[0, 1], default=0,
                    help="1: a candidate joins the cache only if its gain per backend read exceeds --exchange-read-weight")
    ap.add_argument("--exchange-read-weight", type=float, default=1.0,
                    help="--exchange-read-cost 1: weighted hits one backend read must buy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-queries", type=int, default=None, help="truncate the stream")
    ap.add_argument("--out", type=str, default=None)
    return ap


def main():
    args = make_parser().parse_args()
    K_LIMIT[0] = args.max_ball_k
    global K_VALUES
    if getattr(args, "ball_k_series", False):
        # 11-28 vary k: the 1-2-5 series from k up to the stored rank lists (500): k = 10 gives exactly the default sizes; k = 1 gives
        # 1 ... 500 (the scaled menu stopped at 50 k, the default one started at 10)
        K_VALUES = tuple(m * args.k for m in (1, 2, 5, 10, 20, 50, 100, 200, 500) if m * args.k <= 500)
        logger.info(f"ball sizes: 1-2-5 series from k = {args.k}: {K_VALUES}")
    elif getattr(args, "ball_k_scale", False):
        # 11-27 vary k: ball sizes scale with k (k x 1, 2, 5, 10, 20, 50: at k = 10 exactly the default sizes), at most 500 (the
        # stored rank lists)
        K_VALUES = tuple(m * args.k for m in (1, 2, 5, 10, 20, 50) if m * args.k <= 500)
        logger.info(f"ball sizes scaled with k = {args.k}: {K_VALUES}")
    D, streams = load(args.prep, args)
    if args.stream in ("shiftA", "shiftB"):       # doc 9aw: one phase of the shift stream alone (stationary oracle)
        ph_ = streams["phase_shift"] if "phase_shift" in streams.files else streams["phase"]
        sA = {k: streams[k] for k in streams.files}
        sA[args.stream] = streams["shift"][ph_ == (0 if args.stream == "shiftA" else 1)]

        class _S(dict):
            files = property(lambda self_: list(self_.keys()))
        streams = _S(sA)
    if args.warmup is None:         # from the FULL stream (--max-queries truncates it for the states)
        args.warmup = min(20000, len(streams[args.stream]) // 5)
    stream = streams[args.stream][:args.max_queries]
    out = Path(args.out or Path(args.prep) / f"sim_{args.stream}_b{args.budget:g}")
    out.mkdir(parents=True, exist_ok=True)
    if args.alarm_audit_rate is None:
        args.alarm_audit_rate = args.audit_rate
    if args.method in ("lru", "ogreedy"):
        args.response = "recal"
    if args.method in ("aker", "qvcache"):
        from simulations.approximate_hits import online_baselines as ob
        cls = (ob.AkerRealSim if getattr(args, "aker_real", False) else ob.Aker) if args.method == "aker" else (
            ob.QVCacheCore if getattr(args, "cache_impl", "python") == "core" else ob.QVCache)
        res = dict(cls(D, stream, args).run(), method=args.method, args=vars(args))
    else:
        if getattr(args, "mem_report", None):
            from simulations.approximate_hits import mem_probe
            mem_probe.snapshot(args.mem_report, "before_sim")
        sim = Sim(D, stream, args)
        sim.mem_snapshot("after_init")
        res = sim.run(args.method)
        sim.mem_snapshot("end")
        res["maintenance_cpu"] = maintenance_cpu(res["cost"], len(stream))
    res["git_commit"] = git_commit()
    res["native_bytes"] = int(D.get("native_bytes", 4))
    if "backend_recall_measured" in D:
        res["backend"] = dict(D["backend_recall_measured"],
                              target=args.backend_target if (args.backend_file or args.backend_stream_labels)
                              else args.backend_recall, file=args.backend_file or args.backend_stream_labels)
        logger.info(f"backend recall measured {D['backend_recall_measured']}")
    key = f"phase_{args.stream}"
    if key in streams.files or (args.stream == "shift" and "phase" in streams.files):
        phase = streams[key] if key in streams.files else streams["phase"]
        res["phase_start"] = int(np.argmax(phase[:len(stream)] == 1))
        # start position of every phase (multishift: phases 0..3)
        ph = phase[:len(stream)]
        res["phase_starts"] = [0] + (np.flatnonzero(np.diff(ph)) + 1).tolist()
    name = f"{args.method}{args.tag}.json"
    (out / name).write_text(json.dumps(res))
    logger.info(f"wrote {out / name}")


if __name__ == "__main__":
    main()

