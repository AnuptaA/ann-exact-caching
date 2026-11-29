#!/usr/bin/env python3
"""Composed single-client latency of every cache in front of pgvector (11-29), per deployment:
  per request = the cache path's measured time (the timed run's timing.dt_ms) + for a miss, pgvector's mean measured latency in that
  deployment (results/<root>/<w>/backend_s50.json, LIMIT 10 at the tuned hnsw.ef_search); speedup = pgvector alone / that mean.
Runs: ours   pg_v8/<w>/b<b>/timed/ogreedy.json (the v8 default; --ours-root)
      Aker, Proximity+   pg_aker/<w>/b<b>/{aker,prox}_timed/aker.json
      QVCache   qvcache_det_pg/<w>/b<b>/runs/timedf_<setting>.json (the cache path; its fetches are background work, as in the replays)
Recall of hits is against pgvector's answers. Caveat: a miss is charged LIMIT 10; ours asks for its deeper admission list on a miss
(LIMIT 100-500), which costs about the same in memory (SPACEV 15.93 vs 15.71 ms) but needs one more heap read per extra row in the
disk-bound deployments (TriviaQA / LAION / MedRAG in the 16 GB container), not measured yet.

-> results/latest/pg_compose.md (and printed)
  python3 simulations/approximate_hits/pgvector/pg_compose.py [--ours-root pg_v8]
"""
import json
import glob
import argparse
from pathlib import Path

import numpy as np

RES = Path("simulations/approximate_hits/results")
DEPS = [("aker", "timing_pg", "16 GB container, 128 kB shared buffers (Aker's setting)"),
        ("pg25", "timing_pg_pg25", "16 GB container, 4 GB shared buffers (pgvector's 25% rule)"),
        ("host", "timing_pg_host", "no memory limit, 92 GB shared buffers, index and table in memory")]
WS = ["spacev-aker-0.99", "spacev-aker-0.6", "triviaqa-ip-0.99", "triviaqa-ip-0.6", "rc-diffusiondb", "medrag-ip-100k"]
BUDGETS = {"medrag-ip-100k": ("0.0001", "0.0003", "0.001", "0.003"), "triviaqa-ip-0.6": ("0.01", "0.1"), "triviaqa-ip-0.99": ("0.01", "0.1")}
DEFAULT_B = ("0.003", "0.01", "0.03", "0.1")


def done(f):
    f = Path(f)
    return f.exists() and (f.parent / "DONE").exists()


def sim_run(f):
    """(hit list, dt_ms list, recall of hits over the whole run) of an online_sim / online_baselines timed run"""
    r = json.loads(Path(f).read_text())
    t = r["timing"]
    L = r["log"]
    s = sum(b["served"] for b in L)
    rec = sum(b["served_retention_sum"] for b in L) / s if s else float("nan")
    return np.asarray(t["hit"], bool), np.asarray(t["dt_ms"], float), rec


def qv_run(f):
    r = json.loads(Path(f).read_text())
    t = r["timing"]
    return np.asarray(t["hit"], bool), np.asarray(t["dt_ms"], float), float(np.mean(r["retention"]))


def runs(w, b, ours_root):
    out = {}
    f = RES / ours_root / w / f"b{b}" / "timed" / "ogreedy.json"
    if done(f):
        out["ours"] = sim_run(f)
    for mode, name in (("aker", "Aker"), ("prox", "Proximity+")):
        f = RES / "pg_aker" / w / f"b{b}" / f"{mode}_timed" / "aker.json"
        if done(f):
            out[name] = sim_run(f)
    qv = sorted(glob.glob(str(RES / "qvcache_det_pg" / w / f"b{b}" / "runs" / "timedf_*.json")))
    if qv:
        out["QVCache"] = qv_run(qv[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours-root", default="pg_v8")
    a = ap.parse_args()
    techs = ["ours", "Aker", "Proximity+", "QVCache"]
    txt = ["Composed single-client latency in front of pgvector: hit % / recall of hits / speedup over pgvector alone "
           f"(ours = {a.ours_root}). A miss costs pgvector's mean measured latency in that deployment. Bold: fastest among those "
           "whose recall of hits is >= 0.89; *: recall below 0.89.", ""]
    cache = {}
    for dep, root, desc in DEPS:
        txt += [f"### {dep}: {desc}", "", "| cell | pgvector ms | " + " | ".join(techs) + " |", "|---" * (len(techs) + 2) + "|"]
        for w in WS:
            f = RES / root / w / "backend_s50.json"
            if not f.exists():
                txt.append(f"| {w} | (not measured) |" + " |" * len(techs))
                continue
            L = json.loads(f.read_text())["limit10"]["mean_ms"]
            for b in BUDGETS.get(w, DEFAULT_B):
                key = (w, b)
                if key not in cache:
                    cache[key] = runs(w, b, a.ours_root)
                R = cache[key]
                cells = []
                best = None
                for t in techs:
                    if t not in R:
                        cells.append("-")
                        continue
                    hit, dt, rec = R[t]
                    comp = float(np.mean(dt + np.where(hit, 0.0, L)))
                    sp = L / comp
                    cells.append([100 * hit.mean(), rec, sp])
                    if rec >= 0.89 and (best is None or sp > best):
                        best = sp
                row = []
                for c in cells:
                    if c == "-":
                        row.append("-")
                    else:
                        s = f"{c[0]:.1f}% / {c[1]:.3f}{'*' if c[1] < 0.89 else ''} / {c[2]:.2f}x"
                        row.append(f"**{s}**" if best is not None and abs(c[2] - best) < 1e-9 and c[1] >= 0.89 else s)
                txt.append(f"| {w} {100 * float(b):g}% | {L:,.1f} | " + " | ".join(row) + " |")
        txt.append("")
    out = "\n".join(txt) + "\n"
    (RES / "latest").mkdir(exist_ok=True)
    (RES / "latest" / "pg_compose.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
