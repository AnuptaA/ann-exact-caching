"""LanceDB modeled report of one cell (p13-lance): hit rate and recall of the simulated runs, the modeled speedup over LanceDB alone
with the miss-fetch rule (miss_fetch.py) and with synchronous deep fetches, and the S3 reads per query of both.

  python simulations/approximate_hits/lance_report.py --cell C --res RES --runs DIR --out report.json

Inputs: DIR/<cell>[<tag>]_R100_lancepq_s*/ogreedy.json (accuracy), DIR/<cell>_R100_lancepq_timed_s0/ogreedy.json (cache path),
RES depth-latency and S3-read files of the cell's LanceDB backend (the locations differ by dataset, the first present is used)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from simulations.approximate_hits import miss_fetch

T = 0.9
WINDOW = 5000
DEEP_KEY = "deep_R100"


def depth_candidates(res, cell):
    r = Path(res)
    return [r / "timing_v6" / f"{cell}-lance" / "depth" / "lance_depth_latency.json",
            r / "backend_timing" / f"{cell}-lance" / "lance_depth_latency.json",
            r / "timing_v6" / f"{cell}-lance" / "deep_curve.json"]


def reads_candidates(res, cell):
    r = Path(res)
    return [r / "timing_v6" / f"{cell}-lance" / "depth" / "lance_s3_reads.json",
            r / "backend_timing" / f"{cell}-lance" / "s3_reads" / "lance_s3_reads.json"]


def first_json(paths):
    for p in paths:
        if p.exists():
            return json.loads(p.read_text()), p
    return None, None


def run_stats(path):
    result = json.loads(Path(path).read_text())
    warmup = result["args"].get("warmup") or 0
    log = result["log"]
    post = [b for b in log if b["t"] > warmup] or log
    n = sum(b["n"] for b in post)
    served = sum(b["served"] for b in post)
    recall_sum = sum(b["served_retention_sum"] for b in post)
    exact_sum = sum(b["served_retention_exact_sum"] for b in post)
    windows, cn, cs, cr = [], 0, 0, 0.0
    for b in post:
        cn += b["n"]
        cs += b["served"]
        cr += b["served_retention_sum"]
        if cn >= WINDOW:
            windows.append(cr / cs if cs else 1.0)
            cn = cs = 0
            cr = 0.0
    return {"hit": served / n, "recall_of_hits": recall_sum / max(served, 1),
            "recall_of_hits_exact_ranking": exact_sum / max(served, 1), "windows": len(windows),
            "windows_below_T": sum(w < T for w in windows)}


def curve_ms(doc):
    block = doc.get("queries") or doc.get("settings")
    return {k: v["mean_ms"] for k, v in block.items()}


def build(cell, res, runs, tag=""):
    """tag: "" for the decision budget, "_b<budget>" for the runs of another budget (their names carry it)."""
    runs = Path(runs)
    seeds = sorted(runs.glob(f"{cell}{tag}_R100_lancepq_s[0-9]*/ogreedy.json"))
    if not seeds:
        raise SystemExit(f"no accuracy runs of {cell} in {runs}")
    acc = {p.parent.name.rsplit("_s", 1)[1]: run_stats(p) for p in seeds}
    hit = float(np.mean([a["hit"] for a in acc.values()]))
    timed = runs / f"{cell}{tag}_R100_lancepq_timed_s0" / "ogreedy.json"
    cache_ms = float(np.mean(json.loads(timed.read_text())["timing"]["dt_ms"])) if timed.exists() else None
    depth, depth_path = first_json(depth_candidates(res, cell))
    if depth is None:
        raise SystemExit(f"no LanceDB depth-latency file for {cell} under {res}")
    curve = curve_ms(depth)
    normal, deep = curve["normal"], curve[DEEP_KEY]
    reads, reads_path = first_json(reads_candidates(res, cell))
    reads_q = {k: v["s3_reads_per_query"] for k, v in reads["queries"].items()} if reads else None
    reads_unit = "s3 reads"
    if reads_q is None and "settings" in depth:         # MedRAG: the formula of vectors fetched, not measured reads
        reads_q = {k: v["s3_vectors_formula"] for k, v in depth["settings"].items()}
        reads_unit = "vectors (formula)"
    rule = miss_fetch.mode(normal, deep)
    out = {"cell": cell, "hit_rate": hit, "seeds": acc, "cache_ms": cache_ms, "normal_ms": normal, "deep_ms": deep,
           "rule": rule, "depth_file": str(depth_path), "reads_file": str(reads_path) if reads_path else None}
    if cache_ms is not None:
        for name, fetch in (("rule", "auto"), ("sync", "sync"), ("background", "background")):
            out[f"composed_ms_{name}"] = miss_fetch.composed_ms(hit, cache_ms, normal, deep, fetch)
            out[f"speedup_{name}"] = normal / out[f"composed_ms_{name}"]
    if reads_q:
        n_reads, d_reads = reads_q["normal"], reads_q[DEEP_KEY]
        out["reads_unit"] = reads_unit
        out["s3_reads_per_query"] = {"normal": n_reads, "deep": d_reads, "sync": miss_fetch.backend_work(hit, n_reads, d_reads, "sync"),
                                     "background": miss_fetch.backend_work(hit, n_reads, d_reads, "background"),
                                     "rule": miss_fetch.backend_work(hit, n_reads, d_reads, rule)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--res", default="simulations/approximate_hits/results")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    report = build(a.cell, a.res, a.runs, a.tag)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("cell", "hit_rate", "rule") if k in report}))


if __name__ == "__main__":
    main()
