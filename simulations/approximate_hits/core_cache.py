#!/usr/bin/env python3
"""The simulator's cache (online_sim.Cache) backed by the C++ core (doc 9ah, milestone 2).

online_sim.Cache keeps the cheap bookkeeping (entries, ball / shell geometry from the backend's ranked
lists, vector refcounts, the shell sample's sampling rate p, labels) and rebuilds every array the hit
decision needs (cached vectors, quantized shell sample, per-entry sample lists) in prepare() after any
change: fine once per 1,000-request batch, ~1 s per change on large caches, i.e. impractical per request.
CoreCache keeps that bookkeeping (it subclasses Cache) and mirrors every add / remove into the core
incrementally; features() asks the core. The controllers (greedy, rebuild, LRU, continuous greedy,
calibration, drift tests) run unchanged on it.

Differences to Cache, by design:
  - the shell sample's quantization range (per dimension) is fixed when the sample is first filled (the
    warm-up) instead of recomputed at every prepare(); identical while the cache is static
  - database changes (inserts / deletes): entries are updated in place (data_changed, 11-26)
Run with .venv-core (Python 3.11): the core is built for it (cachecore/build.sh).
"""
import numpy as np

from simulations.approximate_hits.online_sim import Cache

EPS = 1e-12
FAST_SCORE = 1e9      # the core's score of an exact repeat (fast path, doc 9ak)


class CoreCache(Cache):
    def __init__(self, D, k, R, bits, budget, maintain=True, threads=8, ef1=0, ef2=0, ball_mode="fit", ball_m=64,
                 ball_ef=64, ball_scan_below=1000, repeat_fast=False, shell_code="sq", insert_ef=40, shell_range="minmax", serve_balls=0,
                 pq_dir=None, p_cap=1.0, serve_cert=False, graph_m=32, center_graph_m=16, acct=None):
        super().__init__(D, k, R, bits, budget, maintain=maintain)
        self.acct = acct                 # accounting.Accounting: memory charged in bytes (--memory-accounting bytes); None = v9
        self.p_cap = float(p_cap)        # 11-27: largest shell sampling rate (PQ shells: p reaches 1 and the intruder count scans every sample)
        if not maintain:
            raise ValueError("CoreCache: frozen (unmaintained) balls are not supported")
        from simulations.approximate_hits.cachecore import Core
        self._db = self.D["db"]
        self._q = self.D["q"]
        self.dim = self._db.shape[1]
        # exact search (headline, ef1 = 0) needs no graph: none is maintained
        self.core = Core(self.dim, k, 0, M=int(graph_m), capacity=int(max(budget, 1024)) + 1024, graph=bool(ef1 > 0))
        self.core.set_threads(threads)
        if center_graph_m != 16:
            self.core.set_center_m(int(center_graph_m))
        self._members_total = 0          # ball members over all entries (member lists, bytes accounting)
        if insert_ef != 40:
            self.core.set_insert_ef(int(insert_ef))
        self.serve_balls = int(serve_balls)       # doc 9an: serve hits from the union of the n best-fit balls
        if self.serve_balls:
            self.core.set_serve_balls(self.serve_balls, int(ef1))
        self.serve_cert = bool(serve_cert)        # 11-28: certified serving (one covering ball, exact scan; else stage 2)
        if self.serve_cert:
            self.core.set_serve_cert(True, int(ef1))
        self.ef1, self.ef2 = ef1, ef2        # 0 / 0: exact search over the cached vectors (headline)
        # how a request's balls are found (doc 9ai): fit = every entry, best fit; fit-m = best fit among the
        # m nearest centers; near = the nearest centers (graph over the centers at search list ball_ef)
        # near-scan = the nearest centers by a full scan (same features as near, exact); near scans caches of at
        # most ball_scan_below entries too (cheaper than the graph there: speed only)
        mode = {"fit": 0, "fit-m": 1, "near": 2, "near-scan": 3}[ball_mode]
        if mode:
            self.core.set_ball_mode(mode, int(ball_m), int(ball_ef), int(ball_scan_below))
        # exact-repeat fast path (doc 9ak): a request equal to a cached center is served that entry's own top-k
        self.repeat_fast = bool(repeat_fast)
        if self.repeat_fast:
            self.core.set_repeat_fast(True)
        # shell sample codes: sq = the simulator's b-bit scalar quantization (4 bits: packed codes in the core);
        # rabitq = 1-bit RaBitQ codes of the raw vectors (doc 9ak; memory still charged at b bits, conservative)
        if shell_code not in ("sq", "rabitq", "pq"):
            raise ValueError(shell_code)
        self.shell_code = shell_code
        if shell_code == "pq":
            # doc 9au: the shell is the backend's in-memory PQ codes (DiskANN): samples are ids, nothing read or coded
            if not pq_dir:
                raise ValueError("--core-shell-code pq needs --core-pq-dir")
            from simulations.approximate_hits.hit_table_aug5 import load_pq
            piv, cen, chunk, codes = load_pq(pq_dir)
            if codes.shape[0] != len(self._db):
                raise ValueError("pq codes do not match the database")
            self._pq_codes = np.ascontiguousarray(codes)
            self._pq = (np.ascontiguousarray(piv, np.float32), np.asarray(cen, np.float32), [int(c) for c in chunk])
            self.core.set_pq(np.ascontiguousarray(piv), list(map(float, cen)), list(map(int, chunk)), self._pq_codes)
        # 4-bit code range per dimension: the sample's min / max, or its 1st / 99th percentile (robust, doc 9al:
        # outliers stretch min / max and coarsen the codes; the robust range matches float counts in the ladder)
        if shell_range not in ("minmax", "robust"):
            raise ValueError(shell_range)
        self.shell_range = shell_range
        self.last_fast = None
        self.qlo = self.qhi = None           # fixed quantization range of the shell sample
        self._holders = {}                   # vector id -> set of entry centers (LRU use marks)
        self._parts = {}                     # entry center -> (ball ids, sample ids) as added to the core (database changes, doc 9aw)
        self.feat_stats = None               # --no-shells: running min, max and distinct values of the intruder feature
        self._core_p = None                  # sampling rate the core's samples were built with
        self._scope_set = None
        self.delete_rule = "oracle"
        self.insert_check = "linear"
        self.insert_m, self.insert_ef = 64, 64
        self.center_graph_m = int(center_graph_m)
        self._lists = {}
        self.update_stats = {"searches": 0, "center_checks": 0, "graph_distances_est": 0, "reads": 0}
        self.reads = 0                       # vectors a real cache reads from the backend (see _count_reads)
        self.index_s = 0.0                   # --shell-scope indexed: seconds spent building the shell index
        self.index_builds = 0
        self.shell_scan_frac = 1.0
        self._scan_set = 1.0
        self._read_exempt = np.empty(0, dtype=np.int64)

    # -- the core mirror ------------------------------------------------------------------
    def _scope(self):
        sb = self.shell_balls if self.shell_scope == "balls" else 0
        if sb != self._scope_set:
            self.core.set_shell_balls(int(sb))
            self._scope_set = sb
        frac = float(self.shell_scan_frac)
        if frac != self._scan_set:
            self.core.set_scan_frac(frac)
            self._scan_set = frac

    def _ensure_index(self):
        """--shell-scope indexed: rebuild the shell index when the live samples changed since the last build."""
        if self.shell_scope != "indexed" or self.core.shell_index_valid():
            return
        if self.shell_code != "pq" or self.acct is None:
            raise SystemExit("--shell-scope indexed needs --core-shell-code pq and --memory-accounting bytes")
        from simulations.approximate_hits import shell_index
        self.acct.shell_index = True
        info = shell_index.build(self.core, self._pq_codes, *self._pq)
        self.index_s += info["seconds"]
        self.index_builds += 1

    def _quantize(self, x):
        if self.bits >= 32 or not len(x):
            return np.asarray(x, np.float32)
        step = np.maximum(self.qhi - self.qlo, EPS) / (2 ** self.bits - 1)
        x = np.clip(np.asarray(x, np.float64), self.qlo, self.qhi)
        return (self.qlo + np.round((x - self.qlo) / step) * step).astype(np.float32)

    def _ball_shell(self, c):
        if self.delete_rule == "oracle":
            return Cache._ball_shell(self, c)
        e = self._lists[int(c)]
        return e["L"][:e["nb"]], e["L"][e["nb"]:]

    def _radius_to(self, c, v):
        return float(np.sqrt(((self._q[c] - self._db[v]) ** 2).sum()))

    def _init_list(self, c):
        """The entry's stored answer list as the backend returned it: ball members then shell, in rank order (R present ids)."""
        c = int(c)
        row = self.D["rank"][c]
        pe, ps, rad = self.geo[c]
        pres = self.D["present"]
        ids = row[:ps]
        ids = ids[(ids >= 0) & pres[np.maximum(ids, 0)]]
        head = row[:pe]
        nb = int(pres[np.maximum(head, 0)][head >= 0].sum())
        self._lists[c] = {"L": ids.astype(np.int64), "nb": nb, "rad": rad}
        self._set_list_geo(c)

    def _set_list_geo(self, c):
        e = self._lists[c]
        self.geo[c] = (e["nb"], len(e["L"]), e["rad"])

    def _entry_parts(self, c):
        ball, shell = self._ball_shell(int(c))
        pres = self.D["present"]
        ball = ball[ball >= 0]
        ball = ball[pres[ball]]                    # only vectors in the database now (inserts join, deletes leave)
        shell = shell[shell >= 0]
        shell = shell[pres[shell]]
        shell = shell[self.D["draw"][shell] < self.p] if (self.qlo is not None or self.bits >= 32 or self.shell_code == "pq") else shell[:0]
        return ball.astype(np.int64), shell.astype(np.int64)

    def _core_add(self, c):
        ball, samp = self._entry_parts(c)
        self._parts[int(c)] = (ball, samp)
        self._members_total += len(ball)
        sv = (np.zeros((0, self.dim), np.float32) if self.shell_code == "pq"
              else np.asarray(self._db[samp], np.float32) if self.shell_code == "rabitq"
              else self._quantize(self._db[samp]))
        self.core.add_entry(int(c), np.asarray(self._q[c], np.float32), float(self.geo[c][2]), ball,
                            np.asarray(self._db[ball], np.float32), samp, sv,
                            float(self.last_used.get(c, 0)))
        for v in ball.tolist():
            self._holders.setdefault(v, set()).add(int(c))
        fresh = np.unique(ball[self._count[ball] == 0])
        self._fetched += len(fresh)
        self._count_reads(fresh)
        self.samp_fetched = getattr(self, "samp_fetched", 0) + len(samp)     # shell-sample vectors (re)coded (doc 9as)
        # 11-21: vectors a real cache must read for its shell sample: only ones no current entry samples already (a
        # resized or re-added entry re-codes its sample, but those vectors are in memory)
        if self.shell_code == "pq":
            samp = samp[:0]                      # nothing to read: the backend's codes are in memory
        if not hasattr(self, "_samp_count"):
            self._samp_count = np.zeros(len(self._db), dtype=np.int32)
        if len(samp):
            su = np.unique(samp)
            self.samp_new = getattr(self, "samp_new", 0) + int((self._samp_count[su] == 0).sum())
            self._samp_count[su] += 1
        np.add.at(self._count, ball, 1)

    def _core_remove(self, c):
        ball, samp = self._parts.pop(int(c))        # exactly what was added (the database may have changed since)
        self._members_total -= len(ball)
        if hasattr(self, "_samp_count"):
            if len(samp):
                su = np.unique(samp)
                self._samp_count[su] = np.maximum(self._samp_count[su] - 1, 0)
        np.subtract.at(self._count, ball, 1)
        for v in ball.tolist():
            h = self._holders.get(v)
            if h is not None:
                h.discard(int(c))
                if not h:
                    del self._holders[v]
        self.core.remove_entry(int(c))
        # evicted vectors stay as deleted graph nodes / dead slots: compact when they pile up (background)
        if self.core.dead_slots() > 0.3 * max(self.core.n_cached(), 1) and self.core.dead_slots() > 1000:
            self.core.rebuild_index(32)      # frees evicted vectors' slots; rebuilds the graph if there is one

    def _quant_range(self, sid):
        """The shell sample's code range (first time only), from the sample at the current p: min / max or robust
        percentiles. True if it was just set."""
        if not (self.qlo is None and self.bits < 32 and self.shell_code != "pq"):
            return False
        samp = sid[self.D["draw"][sid] < self.p]
        if not len(samp):
            return False
        x = np.asarray(self._db[samp], np.float64)
        if self.shell_range == "robust":
            self.qlo, self.qhi = np.percentile(x, 1, axis=0), np.percentile(x, 99, axis=0)
        else:
            self.qlo, self.qhi = x.min(axis=0), x.max(axis=0)
        self._rq_c = x.mean(axis=0)          # RaBitQ centroid: the first sample's mean
        return True

    def _push_quantizer(self):
        if self.shell_code == "rabitq":
            # random orthogonal rotation, as ballfit_experiments.RaBitQ (seed 0); the core takes P^T
            P, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(self.dim, self.dim)))
            self.core.set_rabitq(list(map(float, self._rq_c)), np.ascontiguousarray(P.T, dtype=np.float32))
        else:   # packed 4-bit codes in the core (identical counts; doc 9ai); other widths stay float32
            self.core.set_quantizer(list(map(float, self.qlo)), list(map(float, self.qhi)), int(self.bits))

    def data_changed(self, ids=None):
        """Inserts / deletes (doc 9aw, 11-26): the entries whose ranking prefix (ball + shell) holds a changed vector get their geometry
        recomputed (a ball keeps K present vectors, so its radius shrinks when vectors join and grows when they leave) and are
        updated IN PLACE in the core: only the vectors that joined or left the ball / sample touch refcounts, the graph and the sample
        pool. ids: the changed vector ids (None: every entry)."""
        Cache.data_changed(self)
        if not self.entries:
            return
        if self.delete_rule != "oracle" or self.insert_check != "linear":
            return self._data_changed_lists(ids)
        if ids is None:
            todo = list(self.entries)
        else:
            hit = np.zeros(self.n_db, dtype=bool)
            hit[np.asarray(ids, dtype=np.int64)] = True
            todo = [c for c in self.entries if hit[self.D["rank"][c][:self.geo[c][1]]].any()]
        for c in todo:
            self.regeo(c)
            self._core_update(c)
        self.n_data_refresh = getattr(self, "n_data_refresh", 0) + len(todo)

    def _data_changed_lists(self, ids):
        """Updates for --delete-rule shrink | refill | requery and --insert-check center-hnsw. An entry keeps the answer
        list the backend gave it (R ids in rank order); its ball is a prefix of that list. Changes edit the list instead of
        reading the precomputed full ranking.
        Delete: shrink keeps the radius and nothing joins. refill promotes the next list id so the ball keeps K members
        (the radius moves out; the ball shrinks once the list is exhausted). requery is refill, plus one backend search
        when a ball falls below K / 2 members.
        Insert: found by --insert-check (distance to every center, or the m nearest centers by the center graph) and
        joins the list when it is inside the entry's outer radius. Entries the check misses do not hear of it."""
        pres = self.D["present"]
        ids = np.unique(np.asarray(ids, dtype=np.int64))
        ins, dele = ids[pres[ids]], ids[~pres[ids]]
        shrink = self.delete_rule == "shrink"
        reads0 = self.reads
        self._read_exempt = ins
        touched = set()
        if len(dele):
            for c, e in self._lists.items():
                gone = np.isin(e["L"], dele)
                if not gone.any():
                    continue
                if shrink:
                    e["nb"] -= int(gone[:e["nb"]].sum())
                e["L"] = e["L"][~gone]
                if not shrink:
                    self._refill(c)
                touched.add(c)
        if len(ins):
            self._apply_inserts(ins, touched, shrink)
        redo = []
        for c in touched:
            if self.delete_rule == "requery" and 2 * self._lists[c]["nb"] < self.entries[c]:
                redo.append(c)
                continue
            self._set_list_geo(c)
            self._core_update(c)
        for c in redo:
            self.update_stats["searches"] += 1
            self.add(c, self.entries[c], fresh=True)
        self._read_exempt = np.empty(0, dtype=np.int64)
        self.update_stats["reads"] += self.reads - reads0
        self.n_data_refresh = getattr(self, "n_data_refresh", 0) + len(touched)

    def _refill(self, c):
        e = self._lists[c]
        e["nb"] = min(self.entries[c], len(e["L"]))
        if e["nb"]:
            e["rad"] = self._radius_to(c, e["L"][e["nb"] - 1])

    def _apply_inserts(self, ins, touched, shrink):
        cs = np.fromiter(self._lists.keys(), dtype=np.int64, count=len(self._lists))
        C = np.asarray(self._q[cs], np.float32)
        outer = np.array([self._radius_to(int(c), self._lists[int(c)]["L"][-1]) if len(self._lists[int(c)]["L"]) else -1.0
                          for c in cs])
        row_of = {int(c): i for i, c in enumerate(cs)}
        for v in ins.tolist():
            x = np.asarray(self._db[v], np.float32)
            if self.insert_check == "center-hnsw":
                found = self.core.center_search(x, self.insert_m, self.insert_ef)
                self.update_stats["center_checks"] += len(found)
                self.update_stats["graph_distances_est"] += self.insert_ef * 2 * self.center_graph_m
                idx = np.array([row_of[c] for c in found if c in row_of], dtype=np.int64)
            else:
                idx = np.arange(len(cs))
                self.update_stats["center_checks"] += len(cs)
            if not len(idx):
                continue
            d = np.sqrt(((C[idx] - x) ** 2).sum(axis=1))
            for i, dv in zip(idx[d <= outer[idx]].tolist(), d[d <= outer[idx]].tolist()):
                c = int(cs[i])
                e = self._lists[c]
                dl = np.sqrt(((np.asarray(self._db[e["L"]], np.float32) - np.asarray(self._q[c], np.float32)) ** 2).sum(axis=1))
                pos = int(np.searchsorted(dl, dv, side="right"))
                e["L"] = np.insert(e["L"], pos, v)[:self.R]
                if shrink:
                    e["nb"] += int(dv <= e["rad"])
                else:
                    self._refill(c)
                outer[i] = self._radius_to(c, e["L"][-1])
                touched.add(c)

    def check(self):
        """Consistency of the Python bookkeeping with the core (debug: CORE_CHECK=1)."""
        n_py = int((self._count > 0).sum())
        n_core = int(self.core.n_cached())
        assert n_py == n_core, f"cached vectors: python {n_py}, core {n_core}"
        for c in list(self.entries)[:200]:
            ball, samp = self._entry_parts(c)
            ob, osamp = self._parts[int(c)]
            assert set(ball.tolist()) == set(ob.tolist()) and set(samp.tolist()) == set(osamp.tolist()), f"entry {c} out of date"
        return n_core

    def _core_update(self, c):
        """Move the entry's ball and sample in the core from what was added (self._parts) to what they are now (geometry, presence, p)."""
        old_ball, old_samp = self._parts[int(c)]
        ball, samp = self._entry_parts(c)
        ba, br = np.setdiff1d(ball, old_ball), np.setdiff1d(old_ball, ball)
        sa, sr = np.setdiff1d(samp, old_samp), np.setdiff1d(old_samp, samp)
        sv = (np.zeros((0, self.dim), np.float32) if self.shell_code == "pq"
              else np.asarray(self._db[sa], np.float32) if self.shell_code == "rabitq" else self._quantize(self._db[sa]))
        self.core.update_entry(int(c), float(self.geo[c][2]), ba, np.asarray(self._db[ba], np.float32), br, sa, sv, sr)
        for v in ba.tolist():
            self._holders.setdefault(v, set()).add(int(c))
        for v in br.tolist():
            h = self._holders.get(v)
            if h is not None:
                h.discard(int(c))
                if not h:
                    del self._holders[v]
        fresh = np.unique(ba[self._count[ba] == 0]) if len(ba) else ba
        self._fetched += len(fresh)
        self._count_reads(fresh)
        np.add.at(self._count, ba, 1)
        np.subtract.at(self._count, br, 1)
        if hasattr(self, "_samp_count") and self.shell_code != "pq":
            if len(sa):
                self._samp_count[np.unique(sa)] += 1
            if len(sr):
                su = np.unique(sr)
                self._samp_count[su] = np.maximum(self._samp_count[su] - 1, 0)
        self._parts[int(c)] = (ball, samp)
        self._members_total += len(ball) - len(old_ball)
        if self.core.dead_slots() > 0.3 * max(self.core.n_cached(), 1) and self.core.dead_slots() > 1000:
            self.core.rebuild_index(32)

    def _resync_samples(self):
        """p changed after the first fill (database changes, shadow rebuilds): the entries' sampled shells change. The sample is
        draw < p, so only the vectors whose draw lies between the old and new p move: updated in place per entry (11-26; it used to
        remove and re-add every entry). A new quantizer range (first sample only) re-codes everything."""
        ents = list(self.entries)
        new_range = self._quant_range(self.shell_ids())     # before the entries leave the core
        if new_range:
            for c in ents:
                self._core_remove(c)
            self._push_quantizer()
            for c in ents:
                self._core_add(c)
        else:
            for c in ents:
                self._core_update(c)
        self._core_p = self.p
        self.core.set_sample_rate(float(self.p))

    # -- Cache interface ------------------------------------------------------------------
    # bookkeeping kept incrementally (Cache recomputes it from every entry after any change, which per-request
    # updates cannot afford): vector refcounts (_count) in _core_add / _core_remove, sizes from the core
    def _update_members(self):
        self._members_dirty = False

    def n_cached(self):
        return int(self.core.n_cached())

    def charge_report(self):
        """Bytes charged by component (--memory-accounting bytes)."""
        return self.acct.charge(self.n_cached(), int(self.core.n_samples()), len(self.entries), self._members_total,
                                self.core.graph_bytes(), self.core.center_graph_bytes())

    def overhead_units(self):
        """Pool vectors charged for everything but the cached vectors and the shell samples (bytes accounting)."""
        if self.acct is None:
            return 0.0
        return self.acct.overhead_bytes(self.charge_report()) / self.acct.unit

    def memory(self):
        if self.acct is not None:
            c = self.charge_report()
            return sum(c.values()) / self.acct.unit
        return float(self.core.memory(self.bits))

    def shell_ids(self, cached=None):
        """The shell: union of the entries' shells minus cached vectors (on demand: set_p_to_fill). cached: boolean
        mask of the cached vectors, for when the core does not hold the entries yet (first fill)."""
        if not self.entries:
            return np.empty(0, dtype=np.int64)
        sh = np.unique(np.concatenate([self._ball_shell(int(c))[1] for c in self.entries]))
        sh = sh[sh >= 0]
        return sh[self._count[sh] == 0] if cached is None else sh[~cached[sh]]

    def add(self, c, K, shallow=False, fresh=False):
        """fresh: re-create the entry from the backend's current ranking. Without it, a non-oracle rule resizes an existing entry
        inside its stored answer list (growth never goes past the list)."""
        if c in self.entries:
            if self.delete_rule != "oracle" and not fresh:
                return self._resize_in_list(c, K)
            self._read_exempt = self._parts[int(c)][0]
            self._core_remove(c)
        super().add(c, K, shallow=shallow)
        if self.delete_rule != "oracle":
            self._init_list(c)
        self._core_add(c)
        self._read_exempt = np.empty(0, dtype=np.int64)

    def _resize_in_list(self, c, K):
        self.entries[c] = K
        self._refill(c)
        self._set_list_geo(c)
        self._members_dirty = self._dirty = True
        self._core_update(c)

    def _count_reads(self, ids):
        """Vectors newly cached, minus those the cache already held before the operation (a re-created entry's old ball) and those
        that arrived with an insert."""
        ids = ids[~np.isin(ids, self._read_exempt)] if len(self._read_exempt) else ids
        self.reads += len(ids)

    def remove(self, c):
        self._core_remove(c)
        self._lists.pop(int(c), None)
        super().remove(c)

    def regeo(self, c):
        Cache.add(self, c, self.entries[c], shallow=c in self.shallow)      # the Python-side geometry only; the core is updated in place

    def _fill_p(self, n_cached, n_shell):
        """Largest sampling rate p (<= 1) such that the cached vectors plus the shell sample fit the budget (a
        pq sample costs one 4-byte id: 1 / dim of a vector)."""
        full = n_shell / self.dim if self.shell_code == "pq" else n_shell * self.bits / 32
        room = self.budget - n_cached
        cap = getattr(self, "p_cap", 1.0)
        if self.acct is not None:
            if self.shell_scope == "indexed":
                self.acct.shell_index = True
            full = n_shell * self.acct.sample_units
            room -= self.overhead_units()
            if self.acct.shell_index and full > 0:
                # the index's centroids grow with sqrt(p x n_shell): solve p by iteration, charging the larger of the last two values
                already = self.charge_report()["shell_index"]
                p_old, p = cap, cap
                for _ in range(8):
                    fixed = max(self.acct.index_fixed_bytes(p * n_shell), self.acct.index_fixed_bytes(p_old * n_shell))
                    p_old, p = p, float(np.clip((room - (fixed - already) / self.acct.unit) / full, 0.0, cap))
                return p
        return float(np.clip(room / full, 0.0, cap)) if full > 0 else 0.0

    def set_p_to_fill(self):
        self.p = self._fill_p(self.n_cached(), len(self.shell_ids()))
        self._dirty = True
        if self.p != self._core_p:
            self._resync_samples()

    def replace(self, entries):
        """First fill of the empty core (warm-up): the budget is known, so p and the code range follow from the entries'
        geometry alone, before anything enters the core; every entry is then added once, with its sample. (Adding them
        without samples and swapping the samples in afterwards removed and re-added every entry, tombstoning and
        rebuilding the graph over the ball vectors, which the sample never touches.) Later swaps: the base class."""
        if self.entries or self._core_p is not None:
            return super().replace(entries)
        for c, K in entries.items():
            Cache.add(self, c, K)                    # the Python-side geometry only
            if self.delete_rule != "oracle":
                self._init_list(c)
        cached = np.zeros(self.n_db, dtype=bool)
        for c in self.entries:
            b = self._ball_shell(int(c))[0]
            cached[b[b >= 0]] = True
        sid = self.shell_ids(cached)
        self.p = self._fill_p(int(cached.sum()), len(sid))
        self._dirty = True
        if self._quant_range(sid):
            self._push_quantizer()
        self.core.set_sample_rate(float(self.p))
        for c in list(self.entries):
            self._core_add(c)
        self._core_p = self.p

    def prepare(self):
        """No array rebuild: the core is current. cached_ids for callers that read it (continuous greedy)."""
        self._update_members()
        self.cached_ids = np.flatnonzero(self._count > 0)

    def full_prepare(self):
        """The arrays of Cache.prepare (for cache_state / save_state only)."""
        self._dirty = True
        self._shell = self.shell_ids()          # the core owns the shell; Cache.prepare reads this attribute
        Cache.prepare(self)

    def features(self, qidx):
        self._scope()
        if self._core_p != self.p and len(self.entries):
            self._resync_samples()
        self._ensure_index()
        qidx = np.asarray(qidx, dtype=np.int64)
        xs = np.ascontiguousarray(np.asarray(self._q[qidx], np.float32))
        # features for the controllers (no decision here); with a stage 2 (timing), near = the answer that
        # would be served (lambda -inf: every query takes the stage-2 path), as the labels need
        lam = float("-inf") if (self.ef2 or self.serve_balls or self.serve_cert) else float("inf")
        res = self.core.lookup_batch(xs, lam, int(self.ef1), int(self.ef2))
        hit, score, near, nr, feat = res[:5]
        self.last_fast = np.asarray(res[5], dtype=bool) if len(res) > 5 else np.zeros(len(qidx), bool)
        X = np.asarray(feat, dtype=np.float64)
        if self.feat_stats is not None and len(X):
            st = self.feat_stats
            st["min"], st["max"] = min(st["min"], float(X[:, -1].min())), max(st["max"], float(X[:, -1].max()))
            if len(st["distinct"]) < 16:
                st["distinct"].update(map(float, np.unique(X[:, -1])[:16]))
        near = np.asarray(near, dtype=np.int64)
        if self.core.n_cached() < self.k:
            near[:] = 0
        return X, near

    def scores(self, qidx, model):
        """Model scores; exact repeats (fast path) score FAST_SCORE: served at every cutoff, so calibration
        counts them as hits at every cutoff (their labels: audits, as any hit)."""
        X, near = self.features(qidx)
        s = np.asarray(model(X), dtype=np.float64)
        if self.repeat_fast and self.last_fast is not None and self.last_fast.any():
            s = np.where(self.last_fast, FAST_SCORE, s)
        return s, X, near

    def sync(self, model):
        """Before core decisions: shell scope, samples (p), model coefficients."""
        self._scope()
        if self._core_p != self.p and len(self.entries):
            self._resync_samples()
        self._ensure_index()
        if getattr(self, "_model_id", None) != id(model):
            mp = model.params
            self.core.set_model(list(map(float, mp["mu"])), list(map(float, mp["sd"])),
                                list(map(float, mp["coef"])), float(mp["intercept"]))
            self._model_id = id(model)

    def mark_used(self, near_ids, t):
        """LRU: entries supplying any of the given vector ids were used at t."""
        if not len(near_ids) or not self.entries:
            return
        for v in np.unique(np.asarray(near_ids).ravel()).tolist():
            for c in self._holders.get(v, ()):
                self.last_used[c] = t
