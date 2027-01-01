"""Local cache and loaders for the final results (read-only against S3)."""
import copy
import json
import re
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# "snapshot" reads the files in data/; "bucket" reads the results bucket (RECAL_BUCKET)
SOURCE = os.environ.get("RECAL_SOURCE", "snapshot")
BUCKET = os.environ.get("RECAL_BUCKET")
CACHE = Path(os.environ.get("RECAL_CACHE") or HERE / "cache" / "obj")
_s3 = None
_SNAP = None


def s3():
    global _s3
    if _s3 is None:
        if BUCKET is None:
            raise SystemExit("set RECAL_BUCKET to read from the results bucket")
        import boto3
        _s3 = boto3.client("s3")
    return _s3


def merge(a, b):
    """union of two pruned copies of the same result file"""
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: merge(a[k], b[k]) if k in a and k in b else a[k] if k in a else b[k] for k in {**a, **b}}
    if isinstance(a, list) and isinstance(b, list):
        return [merge(x, y) if x is not None and y is not None else x if y is None else y
                for x, y in zip(a, b)] + a[len(b):] + b[len(a):]
    return a if a not in ({}, [], None) else b


def snap():
    """merged contents of data/results_*.json"""
    global _SNAP
    if _SNAP is None:
        _SNAP = {k: {} for k in ("json", "mean", "exists", "listing", "t02", "perq")}
        for f in sorted((HERE / "data").glob("results_*.json")):
            for k, v in json.loads(f.read_text()).items():
                for key, x in v.items():
                    _SNAP[k][key] = merge(_SNAP[k][key], x) if key in _SNAP[k] else x
    return _SNAP


def fetch(key):
    dst = CACHE / key
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            s3().download_file(BUCKET, key, str(dst))
        except Exception:
            return None
    return dst


def _read_json(key):
    if SOURCE == "snapshot":
        return copy.deepcopy(snap()["json"].get(key))
    p = fetch(key)
    return json.loads(p.read_text()) if p else None


def jget(key):
    d = _read_json(key)
    if d and key in QV_FULL_KEYS:
        d = full_as_final(d, key)
    return d


def full_as_final(d, key):
    """final.json view of a full-stream confirmation run of the QVCache tuning store"""
    a = d["args"]
    return dict(workload=None, budget=None, setting=key.rsplit("/", 1)[1][len("full_"):-len(".json")],
                hit_mean=d["hit_rate"], retention_mean=d["retention"], meets_target_fresh=d["retention"] >= 0.89,
                capacity=a["capacity"], max_regions=a["max_regions"], regions_charged=a["regions_charged"],
                regions_measured=a["regions_charged"], source="full-stream run of the tuning store")


def npget(key):
    """latency arrays; the snapshot keeps only their mean, which is all the scripts use"""
    if SOURCE == "snapshot":
        m = snap()["mean"].get(key)
        return None if m is None else np.array([m])
    p = fetch(key)
    return np.load(p) if p else None


def log_stats(log):
    n = sum(e["n"] for e in log)
    served = sum(e["served"] for e in log)
    ret = sum(e["served_retention_sum"] for e in log)
    return dict(n=n, served=served, hit=served / n if n else float("nan"),
                ret=ret / served if served else float("nan"))


PANELS = [("SPACEV, Zipf 0.6", "spacev-aker-0.6", "spacev"),
          ("SPACEV, Zipf 0.99", "spacev-aker-0.99", "spacev"),
          ("LAION-Prompts", "rc-diffusiondb", "laion"),
          ("TriviaQA, Zipf 0.6", "triviaqa-ip-0.6", "triviaqa"),
          ("TriviaQA, Zipf 0.99", "triviaqa-ip-0.99", "triviaqa"),
          ("MedRAG-Zipf", "medrag-ip-100k", "medrag")]
GRID_BUDGETS = {"spacev-aker-0.6": [0.003, 0.01, 0.03, 0.1], "spacev-aker-0.99": [0.003, 0.01, 0.03, 0.1],
                "rc-diffusiondb": [0.003, 0.01, 0.03, 0.1],
                "triviaqa-ip-0.6": [0.003, 0.01, 0.03, 0.1], "triviaqa-ip-0.99": [0.003, 0.01, 0.03, 0.1],
                "medrag-ip-100k": [0.0003, 0.001, 0.003]}
INCLUDE_5PCT = os.environ.get("FIG_INCLUDE_5PCT") == "1"
BUDGETS = {cell: sorted(bs + [0.05]) if INCLUDE_5PCT and cell != "medrag-ip-100k" else list(bs)
           for cell, bs in GRID_BUDGETS.items()}
DS_DIR = {"spacev": "spacev", "laion": "laion", "triviaqa": "triviaqa", "medrag": "medrag"}
AKER_ROUND = {"spacev": "p16c-aker-timed", "laion": "p16c-aker-timed",
              "triviaqa": "p03c-aker-timed", "medrag": "p24-aker-timed"}
P = "runs/final/"


NEWB = (0.003, 0.03)
GATE = os.environ.get("FIG_NO_GATE") != "1"
FLOOR_TOL = 0.01


def unmet(ret, t=0.9):
    """True when a baseline's recall of hits is below the target floor T - 0.01 (no setting met the target)"""
    return GATE and ret < round(t - FLOOR_TOL, 6)


def gate(r, t=0.9):
    """r, or {'unmet': recall} when the baseline result r misses the target floor"""
    return {"unmet": r["ret"]} if r and unmet(r["ret"], t) else r


NEWB_DS = {"spacev": "spacev", "triviaqa": "triviaqa2"}


def is_newb(ds, b):
    return ds in NEWB_DS and b in NEWB


RERUN_ROUND = "pbc7b-aker-budget-rerun"
RERUN_CELLS = {("spacev-aker-0.6", 0.1), ("rc-diffusiondb", 0.03), ("triviaqa-ip-0.6", 0.03), ("triviaqa-ip-0.99", 0.03)}


PROX_OLD = {("rc-diffusiondb", 0.03), ("triviaqa-ip-0.6", 0.03)}


T12D = f"{P}t12d-spacev-aker003-ext-confirm/spacev/spacev-aker-0.6_b0.003_aker_ext_timed/aker/aker.json"
BASE_PICK = {("spacev-aker-0.6", 0.003, "aker"): T12D}


def baseline_timed(ds, cell, b, mode, strict=False):
    """timed Aker / Proximity+ run; the four cells over the memory budget are read from the pbc7b rerun.
    With strict, a missing file raises"""
    if (cell, b, mode) in BASE_PICK:
        key = BASE_PICK[(cell, b, mode)]
        USED[f"baseline {cell} {b:g} {mode}"] = key
    elif (cell, b) in RERUN_CELLS and not (mode == "prox" and (cell, b) in PROX_OLD):
        key = f"{P}{RERUN_ROUND}/{ds}/{cell}_b{b:g}_rerun_timed/{mode}/out/aker.json"
        USED[f"baseline {cell} {b:g} {mode}"] = key
    else:
        rnd = "p62-aker-newbudgets" if is_newb(ds, b) else AKER_ROUND[ds]
        key = f"{P}{rnd}/{ds}/{cell}_b{b:g}_{mode}_timed/out/aker.json"
    d = jget(key)
    if not d and strict:
        missing_file(f"{mode} timed run of {cell} at {b:g}", key)
    return (d, log_stats(d["log"])) if d else (None, None)


# points that the figures leave out on purpose: (cell, budget, system) -> reason
ABSENT_ON_PURPOSE = {("medrag-ip-100k", 0.0003, "qvcache"): "no QVCache setting meets the target"}


def absent(cell, b, system):
    return (cell, b, system) in ABSENT_ON_PURPOSE


def missing_file(what, *keys):
    raise FileNotFoundError(f"missing data file for {what}: {', '.join(keys)}")


QV_FINAL = {}
for _b in (0.003, 0.01, 0.03, 0.1):
    QV_FINAL[("rc-diffusiondb", _b)] = f"{P}p04-qvcache/laion/rc-diffusiondb_b{_b:g}_final/final.json"
for _b in (0.0003, 0.001, 0.003):
    QV_FINAL[("medrag-ip-100k", _b)] = f"{P}p04-qvcache/medrag/medrag-ip-100k_b{_b:g}_final/final.json"
QV_FINAL[("spacev-aker-0.6", 0.01)] = f"{P}p04-qvcache/spacev/spacev-aker-0.6_b0.01_final/final.json"
QV_FINAL[("spacev-aker-0.6", 0.1)] = f"{P}p04-qvcache/spacev/spacev-aker-0.6_b0.1_final/final.json"
QV_FINAL_EXT = {("triviaqa-ip-0.99", 0.003): f"{P}pbcc2-qvcache-retune/triviaqa2/triviaqa-ip-0.99_b0.003_extconfirm/final_ext.json"}
QV_FINAL[("spacev-aker-0.99", 0.1)] = f"{P}p04-qvcache/spacev/spacev-aker-0.99_b0.1_final/final.json"
QV_FINAL[("spacev-aker-0.99", 0.01)] = f"{P}p16d-qvcache-rerun/spacev/spacev-aker-0.99_b0.01_final/final.json"
QV_FINAL[("triviaqa-ip-0.6", 0.01)] = f"{P}p04-qvcache/triviaqa2/triviaqa-ip-0.6_b0.01_final/final.json"
QV_FINAL[("triviaqa-ip-0.6", 0.1)] = f"{P}p04-qvcache/triviaqa-medrag/triviaqa-ip-0.6_b0.1_final/final.json"
QV_FINAL[("triviaqa-ip-0.99", 0.01)] = f"{P}p04-qvcache/triviaqa-laion/triviaqa-ip-0.99_b0.01_final/final.json"
QV_FINAL[("triviaqa-ip-0.99", 0.1)] = f"{P}p04-qvcache/triviaqa-medrag/triviaqa-ip-0.99_b0.1_final/final.json"


for _cell, _ds in (("spacev-aker-0.6", "spacev"), ("spacev-aker-0.99", "spacev"),
                   ("triviaqa-ip-0.6", "triviaqa"), ("triviaqa-ip-0.99", "triviaqa")):
    for _b in NEWB:
        QV_FINAL[(_cell, _b)] = f"{P}p64-qvcache-newbudgets/{NEWB_DS[_ds]}/{_cell}_b{_b:g}_final/final.json"


QV_FINAL.update(QV_FINAL_EXT)
PBCD2 = f"{P}pbcd2-qvcache-retune/spacev/"
T02 = f"{P}t02-copy-baseline-runs/"
QV_FINAL_BEST = {("spacev-aker-0.6", 0.03): f"{PBCD2}spacev-aker-0.6_b0.03_final/final.json",
                 ("spacev-aker-0.6", 0.1): f"{PBCD2}spacev-aker-0.6_b0.1_final/final.json",
                 ("spacev-aker-0.99", 0.03): f"{PBCD2}spacev-aker-0.99_b0.03_final/final.json",
                 ("spacev-aker-0.99", 0.1): f"{PBCD2}spacev-aker-0.99_b0.1_final/final.json",
                 ("triviaqa-ip-0.99", 0.01): f"{P}qvcache-results/laion/triviaqa-ip-0.99/b0.01/runs/"
                                             "full_D0.0025_m2_p0.9_r32x16_SEQUENTIAL_ALL.json",
                 ("rc-diffusiondb", 0.03): f"{T02}laion/baseline_runs_copy/files/qvcache_det_diskann/"
                                           "rc-diffusiondb/b0.03/runs/full_D0.005_m2_p0.5_r32x16.json",
                 ("spacev-aker-0.6", 0.01): f"{T02}spacev/baseline_runs_copy/files/qvcache_det_diskann_pbcc2/"
                                            "spacev-aker-0.6/b0.01/runs/full_D0.05_m2_p0.9_r16x8_c5000_L256.json",
                 ("spacev-aker-0.99", 0.01): f"{T02}spacev/baseline_runs_copy/files/qvcache_det_diskann_pbcc2/"
                                             "spacev-aker-0.99/b0.01/runs/"
                                             "full_D0.075_m2_p0.9_r16x8_c5000_SEQUENTIAL_ALL.json"}
QV_FULL_KEYS = {v for v in QV_FINAL_BEST.values() if "/runs/full_" in v}
QV_FINAL.update(QV_FINAL_BEST)


def qv_final(cell, b):
    """hit and recall of the final selection; meets is False when no setting reaches the target (the hit rate is then not a result)"""
    key = QV_FINAL.get((cell, b))
    d = jget(key) if key else None
    if not d:
        return None
    meets = not GATE or (d.get("meets_target_fresh") is not False and d["retention_mean"] >= 0.89)
    return dict(hit=d["hit_mean"], ret=d["retention_mean"], setting=d["setting"], meets=meets)


def _keys():
    import pickle
    return [k for k, _ in pickle.load(open(CACHE.parent / "keys.pkl", "rb"))]


def _exists(key):
    if SOURCE == "snapshot":
        return snap()["exists"].get(key, False)
    if (CACHE / key).exists():
        return True
    if (CACHE.parent / "keys.pkl").exists():
        return key in _keys()
    try:
        s3().head_object(Bucket=BUCKET, Key=key)
    except Exception as err:
        if getattr(err, "response", {}).get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return False
        raise
    return True


HEAD_PAIR_ROUND = {"medrag-ip-100k": "u157-recal-state-timed-medrag4"}


def alone_latency(ds, cell):
    """(top-10 alone latency, deep-list alone latency) in ms: the headline pair of the workload.
    p01e base step; MedRAG: u157 base_ref"""
    if cell in HEAD_PAIR_ROUND:
        pre = f"{P}{HEAD_PAIR_ROUND[cell]}/{ds}/{cell}_base_ref/"
    else:
        pre = f"{P}p01e-latency/{ds}/{cell}_base/"
    return (float(np.mean(npget(pre + "backend_s50_lat.npy"))) * 1e3,
            float(np.mean(npget(pre + "backend_deep_lat.npy"))) * 1e3)


NODE_ROUNDS = ("p01e-latency", "p63-latency-newbudgets", "p9zj-newbudgets-v6-tq")


def node_latency(ds, cell, b):
    """mean top-10 latency (ms) of DiskANN with the whole budget b as node cache (timed on a 1,600-query sample),
    on the headline pair: a run from another session is scaled by headline alone / alone of its own session"""
    head = HEAD_PAIR_ROUND.get(cell, "p01e-latency")
    for r in (head,) + NODE_ROUNDS:
        key = f"{P}{r}/{ds}/{cell}_b{b:g}_node/backend_s50_lat.npy"
        x = npget(key)
        if x is not None:
            USED[f"node {cell} {b:g}"] = key
            own = next((m for m in (_mean_ms(f"{P}{r}/{ds}/{cell}_{n}/backend_s50_lat.npy") for n in ("base_ref", "base"))
                        if m is not None), None)
            scale = alone_latency(ds, cell)[0] / own if own else 1.0
            return float(np.mean(x)) * 1e3 * scale
    missing_file(f"node cache run of {cell} at {b:g}",
                 *(f"{P}{r}/{ds}/{cell}_b{b:g}_node/backend_s50_lat.npy" for r in (head,) + NODE_ROUNDS))


def timing_means(t):
    """(mean cache time in ms, hit share) of a timing block; the snapshot stores them precomputed"""
    if "dt_mean" in t:
        return t["dt_mean"], t["hit_mean"]
    return float(np.asarray(t["dt_ms"], float).mean()), float(np.asarray(t["hit"], bool).mean())


def _timing_stats(d, miss_ms):
    dt, hit = timing_means(d["timing"])
    return dict(mean=dt + (1 - hit) * miss_ms, dt=dt, hit=hit)


def qv_timed_file(ds, cell, b):
    """timed run of the reported setting; raises when there is none"""
    q = qv_final(cell, b)
    if q is None:
        missing_file(f"QVCache final selection of {cell} at {b:g}", f"{QV_FINAL.get((cell, b))}")
    pre = f"{P}qvcache-timed/{ds}/{cell}_b{b:g}/"
    want = f"{pre}timed_{q['setting']}.json"
    if _exists(want):
        return want
    if b in NEWB or OFFLINE:
        live = next((k for k in _live(pre) if k == want), None)
        if live:
            return live
    key = _t02_timed(ds, cell, b, q["setting"])
    if key is None:
        missing_file(f"QVCache timed run of {cell} at {b:g}", want,
                     *(f"{T02}{ds}/baseline_runs_copy/files/{s}/{cell}/b{b:g}/runs/timed_{q['setting']}.json" for s in T02_STORES))
    return key


T02_STORES = ("qvcache_det_diskann_pbcc2", "qvcache_det_diskann")


def _t02_timed(ds, cell, b, setting):
    """key of the timed run of the same setting in the t02 copy of the tuning store; None if there is none"""
    if SOURCE == "snapshot":
        return snap()["t02"].get(f"{cell}|{b:g}|{setting}")
    for store in T02_STORES:
        key = f"{T02}{ds}/baseline_runs_copy/files/{store}/{cell}/b{b:g}/runs/timed_{setting}.json"
        if _exists(key):
            return key
    return None


P07_DIR = {"spacev": "spacev", "laion": "laion", "medrag": "medrag", "triviaqa": "triviaqa-spacev"}
P09_DIR = {"spacev": "spacev", "medrag": "medrag", "triviaqa": "triviaqa-medrag"}
QV_DS = {"spacev": ["spacev"], "laion": ["laion"], "medrag": ["medrag"], "triviaqa": ["triviaqa2", "triviaqa-laion", "triviaqa-medrag"]}
SWEEP_B = {"spacev-aker-0.6": 0.01, "spacev-aker-0.99": 0.01, "rc-diffusiondb": 0.01, "triviaqa-ip-0.6": 0.01,
           "triviaqa-ip-0.99": 0.01, "medrag-ip-100k": 0.001}
TS = [0.8, 0.85, 0.9, 0.95]
KS = [1, 5, 10, 100]


def recal_run(key):
    d = jget(key)
    if not d:
        return None
    s = log_stats(d["log"])
    s["budget"] = d["args"].get("budget")
    return s


TK_EXT = {
    ("aker", "rc-diffusiondb", "T0.95"): "u028-eval-tk-ext/laion/rc-diffusiondb_b0.01_aker_T0.95",
    ("prox", "rc-diffusiondb", "T0.95"): "u028-eval-tk-ext/laion/rc-diffusiondb_b0.01_prox_T0.95",
    ("qv", "triviaqa-ip-0.6", "T0.8"): "u007-eval-tk-ext/triviaqa/triviaqa-ip-0.6_b0.01_k10_T0.8",
    ("qv", "triviaqa-ip-0.6", "T0.85"): "u025-eval-tk-ext/triviaqa/triviaqa-ip-0.6_b0.01_k10_T0.85",
    ("qv", "triviaqa-ip-0.6", "k5"): "u041-eval-tk-ext/triviaqa/triviaqa-ip-0.6_b0.01_k5_T0.9",
    ("qv", "medrag-ip-100k", "k5"): "u051-eval-tk-ext/triviaqa/medrag-ip-100k_b0.001_k5_T0.9",
}
# stored full run that beats the extended search's best passing run: (full-run key, cell.json key)
TK_STORED = {
    ("qv", "medrag-ip-100k", "T0.95"): (
        "t02-copy-baseline-runs/medrag/baseline_runs_copy/files/qvcache_det_diskann_pbcc2/medrag-ip-100k/b0.001/runs/"
        "full_D0.0125_m2_p0.9_r32x16_c5000_SEQUENTIAL_ALL.json",
        "t02-copy-baseline-runs/medrag/baseline_runs_copy/files/qvcache_det_diskann_pbcc2/medrag-ip-100k/b0.001/cell.json"),
}


def qv_charge_share(run, cell):
    """logical bytes of a QVCache full run over the budget (sizing rule of qv_bytes.py)"""
    d, coord = cell["dim"], cell["native_coord_bytes"]
    a = -(-d // 8) * 8
    args = run["args"]
    regions = (run.get("pca_regions") or {}).get("end") or args.get("regions_charged", 0)
    dims = args["pca_dim"]
    used = args["capacity"] * (coord * d + 4 * a + 24 + 12) + (dims * d + d + 2 * dims) * 4 + regions * (272 + 2 * dims)
    return used / cell["budget_bytes"]


def tk_ext(kind, cell, suffix):
    """best passing run of an extended T/K search (report.json of the u0xx-eval-tk-ext rounds), or None"""
    if (kind, cell, suffix) in TK_STORED:
        rk, ck = TK_STORED[(kind, cell, suffix)]
        run, cj = jget(f"{P}{rk}"), jget(f"{P}{ck}")
        share = qv_charge_share(run, cj)
        if share > 1.01:
            return None
        USED[f"tk-ext {kind} {cell} {suffix}"] = f"{P}{rk}"
        return dict(hit=run["hit_rate"], ret=run["retention"], setting=rk.split("full_")[1][:-5], meets=True,
                    target=None, src=rk, charge=share)
    d = TK_EXT.get((kind, cell, suffix))
    if d is None:
        return None
    key = f"{P}{d}/report.json"
    r = jget(key)
    best = r.get("best_passing") if r else None
    if not best:
        return None
    USED[f"tk-ext {kind} {cell} {suffix}"] = key
    return dict(hit=best["hit_rate"], ret=best["recall"], setting=best["setting"], meets=True, target=r["target"],
                src=key.replace(P, ""))


def aker_variant(ds, cell, mode, suffix):
    """Aker/Proximity+ run of a T or k variant (T0.8, k5, ...) at the sweep budget; TriviaQA from triviaqa2's untimed runs"""
    b = SWEEP_B[cell]
    ext = tk_ext(mode, cell, suffix)
    if ext:
        return ext
    tries = []
    if ds == "triviaqa":
        tries.append(f"{P}p03-aker/triviaqa2/{cell}_b{b:g}_{mode}_untimed_{suffix}/out/aker.json")
    else:
        tries.append(f"{P}p03-aker/{ds}/{cell}_b{b:g}_{mode}_timed_{suffix}/out/aker.json")
        tries.append(f"{P}p03b-aker-k100/{ds}/{cell}_b{b:g}_{mode}_timed_{suffix}/out/aker.json")
    for k in tries:
        d = jget(k)
        if d:
            s = log_stats(d["log"])
            s["src"] = k.replace(P, "")
            return s
    return None


def aker_t(ds, cell, mode, t):
    if abs(t - 0.9) < 1e-9:
        return aker_k(ds, cell, mode, 10)
    return aker_variant(ds, cell, mode, f"T{t:g}")


def aker_k(ds, cell, mode, k):
    b = SWEEP_B[cell]
    if k == 10:
        _, s = baseline_timed(ds, cell, b, mode)
        return s
    return aker_variant(ds, cell, mode, f"k{k}")


P16D_CELL = ("spacev-aker-0.99", 0.01)
P16D_BUDGET = 10_000_000
QV_OVER = 1.01 * P16D_BUDGET
P16D_SKIP_K = (1, 5)  # miss the target; not put through the extended confirm


def p16d_qv_key(t, k):
    base = f"{P}p16d-qvcache-rerun/spacev/spacev-aker-0.99_b0.01_"
    return f"{base}final_T{t:g}/final_T{t:g}.json" if t is not None else f"{base}k{k}_final/final.json"


def p16d_charge(d):
    """QVCache charge in bytes of a SPACEV p16d final.json (sizing rule of qv_bytes.py, SPACEV 100 dims, 1 byte)"""
    dims = int(re.search(r"_r(\d+)x", d["setting"]).group(1))
    point = 100 + 4 * 104 + 24 + 12
    return d["capacity"] * point + (dims * 100 + 100 + 2 * dims) * 4 + d["regions_measured"] * (272 + 2 * dims)


def qv_variant(ds, cell, t=None, k=None):
    """QVCache final of a T or k variant; a reselect file (p38) replaces the original T file"""
    b = SWEEP_B[cell]
    ext = tk_ext("qv", cell, f"T{t:g}" if t is not None else f"k{k}")
    if ext:
        return ext
    if t is not None and abs(t - 0.9) < 1e-9 or (t is None and k == 10):
        d = jget(QV_FINAL[(cell, b)])
        src = QV_FINAL[(cell, b)]
    elif (cell, b) == P16D_CELL:
        src = p16d_qv_key(t, k)
        d = None if k in P16D_SKIP_K else jget(src)
        if d and p16d_charge(d) > QV_OVER:
            MISSING.add(f"qv {cell} T{t} k{k} over budget")
            d = None
    else:
        d = None
        src = None
        for q in QV_DS[ds]:
            if t is not None:
                base = f"{cell}_b{b:g}_final_T{t:g}"
                for k2 in (f"{P}p38-qv-reselect/{q}/{base}_reselect/final_T{t:g}_reselect.json",
                           f"{P}p04-qvcache/{q}/{base}/final_T{t:g}.json"):
                    d = jget(k2)
                    if d:
                        src = k2
                        break
            else:
                k2 = f"{P}p04-qvcache/{q}/{cell}_b{b:g}_k{k}_final/final.json"
                d = jget(k2)
                src = k2 if d else None
            if d:
                break
    if not d:
        return None
    return dict(hit=d["hit_mean"], ret=d["retention_mean"], setting=d["setting"], meets=d.get("meets_target_fresh"),
                target=d.get("target"), src=src.replace(P, ""))


LANCE_SRC = [("p13-lance", "laion"), ("p13b-lance", "medrag"), ("p13b-lance", "spacev"), ("p37-tq-lance-spacev", "triviaqa-spacev")]


SCALE_NS = (1_000_000, 3_000_000, 10_000_000, 30_000_000, 100_000_000)


ABL_ARMS = ["nodebt", "noshell", "ballk", "bestball", "nocal", "nocalib", "oracle", "exact", "sq4"]
ABL_LABEL = {"final": "final", "nodebt": "no budget", "noshell": "no shells", "ballk": "balls of K",
             "bestball": "best ball", "nocal": "no recal.", "nocalib": "no calib.", "oracle": "oracle",
             "exact": "exact", "sq4": "4-bit"}


SENS = {"batch": ("batch", "1000", "500", "2000"), "window": ("calibration window (cal_span)", "20000", "10000", "40000"),
        "centers": ("centers probed (core_ball_m)", "64", "32", "128"), "scoreballs": ("score balls (n_balls)", "3", "2", "6"),
        "freeball": ("free-memory ball size (og_admit_all)", "20", "10", "40")}
P20_DIR = {"spacev": "spacev", "laion": "laion", "medrag": "medrag", "triviaqa": "triviaqa-medrag"}
SENS_B = SWEEP_B


P21_DIR = {"spacev": "spacev", "laion": "laion", "medrag": "medrag", "triviaqa": "triviaqa-medrag"}
P21_STREAM = {"spacev": "shift"}


# ---------------------------------------------------------------------------
# v13 sources (ReCal). Baselines, DiskANN alone and the node cache keep their old rounds.
# USED records every ReCal source read, for the pre-v13 / no-source report.

USED = {}
MISSING = set()


def _rj(tag, *cands):
    """first existing json among candidate keys; records the source under tag"""
    for k in cands:
        d = jget(k)
        if d:
            USED[tag] = k
            return d
    MISSING.add(tag)
    return None


def _run(tag, *cands):
    d = _rj(tag, *cands)
    if not d:
        return None
    s = log_stats(d["log"])
    s["budget"] = d["args"].get("budget")
    s["src"] = USED[tag].replace(P, "")
    return s


HEAD13 = {"spacev-aker-0.6": [("p94c-v6-headline-v13", "spacev"), ("p96-v6-newbudgets", "spacev")],
          "spacev-aker-0.99": [("p99zzsa-v13-headline099", "spacev"), ("p99zzsb-v13-newbudgets099", "spacev")],
          "rc-diffusiondb": [("pb1-v6-headline", "laion")],
          "triviaqa-ip-0.6": [("p9zle-headline-v13-tq", "triviaqa2")],
          "triviaqa-ip-0.99": [("p9zle-headline-v13-tq", "triviaqa2")],
          "medrag-ip-100k": [("p9zzm1-headline-v13", "medrag")]}
TSW13 = {"spacev-aker-0.6": ("p95-v6-tsweep", "spacev"), "spacev-aker-0.99": ("p99zzsc-v13-tsweep099", "spacev"),
         "rc-diffusiondb": ("pb3-v6-tsweep", "laion"), "medrag-ip-100k": ("p9zzm2-tsweep-v13", "medrag"),
         "triviaqa-ip-0.6": ("p92-tsweep-v6", "triviaqa-medrag"), "triviaqa-ip-0.99": ("p92-tsweep-v6", "triviaqa-medrag")}
VARK13 = {"spacev-aker-0.99": ("p99zzs4-v13-vark", "spacev"), "medrag-ip-100k": ("p9zzm3-vark-v13", "medrag"),
          "triviaqa-ip-0.6": ("p93-vark-v6", "triviaqa-medrag")}
ABL13 = {"spacev-aker-0.6": ("p95c-v6-ablations", "spacev"), "spacev-aker-0.99": ("p99zzsd-v13-ablations099", "spacev"),
         "rc-diffusiondb": ("pb2-v6-ablations", "laion"), "medrag-ip-100k": ("p9zzm4-ablations-v13", "medrag"),
         "triviaqa-ip-0.6": ("p94-ablations-v6", "triviaqa-medrag"), "triviaqa-ip-0.99": ("p94-ablations-v6", "triviaqa-medrag")}
ORC13 = {"spacev-aker-0.6": ("p95d-v6-oracle", "spacev"), "spacev-aker-0.99": ("p99zzse-v13-oracle099", "spacev"),
         "triviaqa-ip-0.6": ("p94b-oracle-v6", "triviaqa-medrag"), "triviaqa-ip-0.99": ("p94b-oracle-v6", "triviaqa-medrag")}
SENS13 = {"spacev-aker-0.6": ("p95e-v6-sensitivity", "spacev"), "spacev-aker-0.99": ("p99zzsf-v13-sensitivity099", "spacev"),
          "rc-diffusiondb": ("pb4-v6-sensitivity", "laion"), "medrag-ip-100k": ("p9zzm5-sensitivity-v13", "medrag"),
          "triviaqa-ip-0.6": ("p95-sensitivity-v6", "triviaqa-medrag"), "triviaqa-ip-0.99": ("p95-sensitivity-v6", "triviaqa-medrag")}
DRIFTX13 = {"spacev": ("p96b-v6-drift-extra", "spacev"), "laion": ("pb6-v6-drift-extra", "laion"),
            "medrag": ("p9zzm7-drift-extra-v13", "medrag"), "triviaqa": ("p97-drift-extra-v6", "triviaqa-medrag")}
UPD13 = {"spacev": ("p99zzs3-v13-updates", "spacev"), "triviaqa-medrag": ("p9zzm8-updates-tq-v13", "triviaqa-medrag")}
LAT13 = {"spacev-aker-0.6": [("p99zzs1-v6-spacev-latency", "spacev")],
         "spacev-aker-0.99": [("p99zzs9-v6-spacev099-latency", "spacev"), ("p99zzsg-v13-latency099-newbudgets", "spacev")],
         "rc-diffusiondb": [("pa8-v6-latency", "laion")],
         "triviaqa-ip-0.6": [("p9zi-latency-v6-tq", "triviaqa"), ("p9zj-newbudgets-v6-tq", "triviaqa")],
         "triviaqa-ip-0.99": [("p9zi-latency-v6-tq", "triviaqa"), ("p9zj-newbudgets-v6-tq", "triviaqa")],
         "medrag-ip-100k": [("p9zza-latency-v6", "medrag")]}
REPLAY13 = {"spacev-aker-0.6": ("p99zzs1-v6-spacev-latency", "spacev", "replay_ours"),
            "spacev-aker-0.99": ("p99zzs9-v6-spacev099-latency", "spacev", "replay_ours"),
            "rc-diffusiondb": ("pa8-v6-latency", "laion", "replay_all"),
            "triviaqa-ip-0.6": ("p9zi-latency-v6-tq", "triviaqa", "replay_ours"),
            "triviaqa-ip-0.99": ("p9zi-latency-v6-tq", "triviaqa", "replay_ours"),
            "medrag-ip-100k": ("p9zzb-replay-v6", "medrag", "replay_all")}
LANCE13 = [("p99zzs7-v13-lance-spacev", "spacev"), ("pb7-v13-lance", "laion"), ("p9zzm9-lance-v13", "medrag"),
           ("p99zzs8-v13-tq-lance-spacev", "triviaqa-spacev"), ("t13c-lance-spacev-rerun", "spacev")]
# SPACEV 0.6 of p99zzs7 was scored against DiskANN answers; t13c reruns it against lance.npz
LANCE_SUPERSEDED = ("p99zzs7-v13-lance-spacev", "spacev-aker-0.6_")


# state-charged reruns (budget = M minus the cache state), 3 seeds each
U098, U100 = "u098-recal-state-full", "u100-recal-state-full2"
STATE_HEAD = {("spacev-aker-0.6", 0.003): (U100, "spacev"), ("spacev-aker-0.6", 0.01): (U098, "spacev"),
              ("spacev-aker-0.6", 0.03): (U098, "spacev"), ("spacev-aker-0.99", 0.003): (U098, "spacev"),
              ("spacev-aker-0.99", 0.01): (U098, "spacev"), ("rc-diffusiondb", 0.003): (U098, "laion"),
              ("medrag-ip-100k", 0.0003): (U098, "medrag"), ("medrag-ip-100k", 0.001): (U098, "medrag"),
              ("triviaqa-ip-0.6", 0.003): (U098, "triviaqa2")}
U107, U102 = "u107-recal-state-spacev-tk", "u102-recal-state-medrag-t"
STATE_T = {("spacev-aker-0.6", t): (U107, "spacev") for t in (0.8, 0.85, 0.95)}
STATE_T.update({("spacev-aker-0.99", t): (U107, "spacev") for t in (0.8, 0.85, 0.95)})
STATE_T[("medrag-ip-100k", 0.95)] = (U102, "medrag")
STATE_K = {("spacev-aker-0.99", 1): (U107, "spacev"), ("spacev-aker-0.99", 5): (U107, "spacev"),
           ("medrag-ip-100k", 100): ("u115-recal-state-medrag-k", "medrag"),
           ("triviaqa-ip-0.6", 100): ("u110-recal-state-laion-k", "triviaqa-laion")}
STATE_SCALE = {(1_000_000, "0.1"): ("u122-recal-state-triviaqa-scale", "spacev-on-triviaqa"),
               (3_000_000, "0.01"): ("u109-recal-state-laion-scale", "spacev-on-laion"),
               (30_000_000, "0.01"): ("u113-recal-state-spacev-scale", "spacev-on-spacev")}
STATE_SCALE_EXTRA = {(3_000_000, "0.1", "0.6"): ("u109-recal-state-laion-scale", "spacev-on-laion")}

# v14 untimed runs (state counted in the budget)
U211, U246B = "u211-v14-untimed-medrag", "u246b-v14-untimed-triviaqa3"
U247M, U248M, U249M = "u247m-v14-untimed-seeds-medrag", "u248m-v14-untimed-batchdouble-medrag", "u249m-v14-untimed-sens-rule-b-medrag"
U237 = "u237-pin-scaling-6b275ca-spacev"
U237B, U239 = "u237b-pin-scaling-9689449-par2-spacev", "u239-pin-scaling-898edb5-spacev"
U240, U241A, U241B = "u240-pin-updates-6fff2a6-triviaqa3", "u241a-pin-updates-28ff21c-one-triviaqa3", "u241b-pin-updates-28ff21c-three-triviaqa3"
U243, U245 = "u243-pin-ablation-1d44fbc-triviaqa3", "u245-pin-ablation-d970629-triviaqa3"
TQ06, TQ099, MEDRAG = "triviaqa-ip-0.6", "triviaqa-ip-0.99", "medrag-ip-100k"
V14_INST = {TQ06: "triviaqa-medrag", TQ099: "triviaqa-medrag", MEDRAG: "medrag"}
STATE_HEAD.update({(TQ06, b): (U246B, "triviaqa3") for b in (0.01, 0.03, 0.1)})
STATE_HEAD.update({(TQ099, b): (U246B, "triviaqa3") for b in (0.003, 0.01, 0.03, 0.1)})
STATE_HEAD[(MEDRAG, 0.003)] = (U211, "medrag")
STATE_SCALE[(30_000_000, "0.1")] = (U237, "spacev-on-spacev")
STATE_SCALE_EXTRA.update({(100_000_000, "0.01", "0.6"): (U237B, "spacev-on-spacev"), (100_000_000, "0.1", "0.6"): (U237B, "spacev-on-spacev"),
                          (100_000_000, "0.1", "0.99"): (U237B, "spacev-on-spacev"),
                          (100_000_000, "0.01", "0.99"): (U237B, "spacev-on-spacev"), (3_000_000, "0.1", "0.99"): (U239, "spacev-on-laion")})
U207 = "u207-v14-untimed-spacev"
U217, U242, U244 = "u217-v14-untimed-laion", "u242-pin-ablation-1d44fbc-laion", "u244-pin-ablation-d970629-laion"
LAION = "rc-diffusiondb"
STATE_HEAD.update({("spacev-aker-0.6", 0.1): (U207, "spacev"), ("spacev-aker-0.99", 0.03): (U207, "spacev"),
                   ("spacev-aker-0.99", 0.1): (U207, "spacev")})
STATE_HEAD.update({(LAION, b): (U217, "laion") for b in (0.01, 0.03, 0.1)})


def state_seeds(tag, rnd, inst, stem):
    runs = [_run(f"{tag} s{s}", f"{P}{rnd}/{inst}/{stem}_s{s}/ogreedy.json") for s in range(3)]
    if not all(runs):
        raise RuntimeError(f"state-charged runs missing for {tag}")
    return runs


def mean_run(runs):
    return dict(runs[0], hit=float(np.mean([r["hit"] for r in runs])), ret=float(np.mean([r["ret"] for r in runs])))


def head_key(cell, b, s):
    if (cell, b) in STATE_HEAD:
        r, i = STATE_HEAD[(cell, b)]
        return [f"{P}{r}/{i}/{cell}_b{b:g}_s{s}/ogreedy.json"]
    return [f"{P}{r}/{i}/{cell}_b{b:g}_s{s}/ogreedy.json" for r, i in HEAD13[cell]]


def recal_untimed(ds, cell, b):
    out = []
    for s in range(3):
        r = _run(f"headline {cell} {b:g} s{s}", *head_key(cell, b, s))
        if r:
            out.append(r)
    return out


def headline_s0(cell, b):
    return _run(f"headline {cell} {b:g} s0", *head_key(cell, b, 0))


def v14_runs(tag, keys):
    runs = [_run(f"{tag} s{i}", f"{P}{r}/{i_}/{stem}/ogreedy.json") for i, (r, i_, stem) in enumerate(keys)]
    return mean_run(runs) if len(runs) > 1 else runs[0]


def v14_t(cell, t):
    """T sweep cells from the v14 runs; None where the old source stays"""
    inst = V14_INST.get(cell)
    if cell in (TQ06, TQ099, MEDRAG) and t in (0.8, 0.85):
        return [(U211, inst, f"{cell}_T{t:g}_s0")]
    if cell == LAION and t in (0.8, 0.85, 0.95):
        return [(U217, "laion", f"{cell}_T{t:g}_s0")]
    if cell == TQ06 and t == 0.95:
        return [(U211, inst, f"{cell}_T0.95_s0"), (U247M, inst, f"{cell}_T0.95_s1"), (U247M, inst, f"{cell}_T0.95_s2")]
    if cell == TQ099 and t == 0.95:
        return [(U249M, inst, f"{cell}_T0.95_ruleb_s{s}") for s in range(3)]
    return None


def recal_t(ds, cell, t):
    b = SWEEP_B[cell]
    if abs(t - 0.9) < 1e-9:
        return headline_s0(cell, b)
    if v14_t(cell, t):
        return v14_runs(f"tsweep {cell} T{t:g}", v14_t(cell, t))
    if (cell, t) in STATE_T:
        r, i = STATE_T[(cell, t)]
        return _run(f"tsweep {cell} T{t:g}", f"{P}{r}/{i}/{cell}_T{t:g}_s0/ogreedy.json")
    r, i = TSW13[cell]
    return _run(f"tsweep {cell} T{t:g}", f"{P}{r}/{i}/{cell}_T{t:g}_s0/ogreedy.json")


# K = 100 reruns at R 250, cap 200 (seed 0); they replace the R 500, cap 500 runs of VARK13
K100_R250 = {"spacev-aker-0.99": ("u089-vark-r250", "spacev"), "triviaqa-ip-0.6": ("u089-vark-r250", "triviaqa-laion"),
             "medrag-ip-100k": ("u093-vark-r250-medrag", "medrag")}


def recal_k(ds, cell, k):
    b = SWEEP_B[cell]
    if k == 10:
        return headline_s0(cell, b)
    if cell in (TQ06, MEDRAG) and k in (1, 5):
        return _run(f"vark {cell} k{k}", f"{P}{U211}/{V14_INST[cell]}/{cell}_k{k}_s0/ogreedy.json")
    if (cell, k) in STATE_K:
        r, i = STATE_K[(cell, k)]
        return _run(f"vark {cell} k{k}", f"{P}{r}/{i}/{cell}_k{k}_s0/ogreedy.json")
    if k == 100 and cell in K100_R250:
        r, i = K100_R250[cell]
        return _run(f"vark {cell} k{k}", f"{P}{r}/{i}/{cell}_k{k}_s0/ogreedy.json")
    if cell not in VARK13:
        return None
    r, i = VARK13[cell]
    return _run(f"vark {cell} k{k}", f"{P}{r}/{i}/{cell}_k{k}_s0/ogreedy.json")


ABL_ARMS = ["nodebt", "noshell", "ballk", "bestball", "nocal", "nocalib", "oracle", "exact"]
ABL_LABEL = {"final": "ReCal", "nodebt": "no budget B", "noshell": "no shells", "ballk": "size K only",
             "bestball": "best ball", "nocal": "no recalibration", "nocalib": "no calibration", "oracle": "oracle",
             "exact": "exact", "sq4": "4-bit"}


NOSHELL13 = {c: ("pbc2-v13-noshell-true", i) for c, i in (("spacev-aker-0.6", "spacev"), ("spacev-aker-0.99", "spacev"), ("rc-diffusiondb", "laion"), ("medrag-ip-100k", "medrag"), ("triviaqa-ip-0.6", "triviaqa2"), ("triviaqa-ip-0.99", "triviaqa2"))}
EXACT13 = {"rc-diffusiondb": ("pbc1-v13-exact-backend", "laion"), "medrag-ip-100k": ("pbc1-v13-exact-backend", "medrag"),
           "triviaqa-ip-0.6": ("pbc1-v13-exact-backend", "triviaqa2"), "triviaqa-ip-0.99": ("pbc1-v13-exact-backend", "triviaqa2")}


U164, U165 = "u164-recal-state-medrag-ablations", "u165-recal-state-medrag-ablations2"


def ablation_run(ds, cell, arm):
    """arms from the v13 ablation round; the oracle (no budget B) from the oracle round where one exists.
    MedRAG 0.1%: state-charged arms (u164; best ball from u165, whose budget accounts for its state)"""
    if arm == "final":
        return headline_s0(cell, SWEEP_B[cell])
    if cell == "medrag-ip-100k":
        r = U165 if arm == "bestball" else U164
        return _run(f"ablation {cell} {arm}", f"{P}{r}/medrag/{cell}_{arm}_s0/ogreedy.json")
    if cell == LAION and arm in ("noshell", "exact"):
        r = U244 if arm == "noshell" else U242
        return _run(f"ablation {cell} {arm}", f"{P}{r}/laion/{cell}_b{SWEEP_B[cell]:g}_{arm}_s0/ogreedy.json")
    if cell == LAION and arm != "noshell_f1":
        return _run(f"ablation {cell} {arm}", f"{P}{U217}/laion/{cell}_{arm}_s0/ogreedy.json")
    if cell in (TQ06, TQ099) and arm in ("noshell", "exact"):
        r = U245 if arm == "noshell" else U243
        return _run(f"ablation {cell} {arm}", f"{P}{r}/triviaqa-medrag/{cell}_b{SWEEP_B[cell]:g}_{arm}_s0/ogreedy.json")
    if cell in (TQ06, TQ099) and arm != "noshell_f1":
        return _run(f"ablation {cell} {arm}", f"{P}{U211}/triviaqa-medrag/{cell}_{arm}_s0/ogreedy.json")
    if arm == "noshell" and cell in NOSHELL13:
        r, i = NOSHELL13[cell]
        return _run(f"ablation {cell} {arm}", f"{P}{r}/{i}/{cell}_b{SWEEP_B[cell]:g}_noshell_s0/ogreedy.json")
    if arm == "noshell_f1":
        r, i = ABL13[cell]
        return _run(f"ablation {cell} {arm}", f"{P}{r}/{i}/{cell}_noshell_s0/ogreedy.json")
    if arm == "exact" and cell in EXACT13:
        r, i = EXACT13[cell]
        return _run(f"ablation {cell} {arm}", f"{P}{r}/{i}/{cell}_b{SWEEP_B[cell]:g}_exact_s0/ogreedy.json")
    if arm == "oracle" and cell in ORC13:
        r, i = ORC13[cell]
    else:
        r, i = ABL13[cell]
    return _run(f"ablation {cell} {arm}", f"{P}{r}/{i}/{cell}_{arm}_s0/ogreedy.json")


MEDRAG_RULEB = {("batch", "half"), ("centers", "double"), ("centers", "half"), ("freeball", "double"), ("freeball", "half"),
                ("scoreballs", "double"), ("scoreballs", "half"), ("window", "half")}


def sens_run(ds, cell, const, side):
    if cell in (TQ06, TQ099, MEDRAG):
        inst = V14_INST[cell]
        name = f"sensitivity {cell} {const} {side}"
        if cell == MEDRAG and (const, side) in MEDRAG_RULEB:
            return _run(name, f"{P}{U249M}/{inst}/{cell}_{const}_{side}_ruleb_s0/ogreedy.json")
        if (const, side) == ("batch", "double") and cell in (TQ06, MEDRAG):
            extra = U247M if cell == TQ06 else U248M
            return v14_runs(name, [(U211, inst, f"{cell}_batch_double_s0"), (extra, inst, f"{cell}_batch_double_s1"),
                                   (extra, inst, f"{cell}_batch_double_s2")])
        return _run(name, f"{P}{U211}/{inst}/{cell}_{const}_{side}_s0/ogreedy.json")
    if cell == LAION and (const, side) != ("centers", "double"):
        return _run(f"sensitivity {cell} {const} {side}", f"{P}{U217}/laion/{cell}_{const}_{side}_s0/ogreedy.json")
    r, i = SENS13[cell]
    return _run(f"sensitivity {cell} {const} {side}", f"{P}{r}/{i}/{cell}_{const}_{side}_s0/ogreedy.json")


def p21_run(ds, cell, variant):
    r, i = DRIFTX13[ds]
    stream = "shift" if ds == "spacev" else "multishift"
    return _rj(f"drift_extra {cell} {variant}", f"{P}{r}/{i}/{cell}_{stream}_{variant}_s0/ogreedy.json")


def p21_unservable(ds, cell):
    r, i = DRIFTX13[ds]
    return _rj(f"unservable {cell}", f"{P}{r}/{i}/{cell}_unservable_report/report.json",
               f"{P}{r}/{i}/{cell}_unservable_ours_s0/report.json")


UPD_STATE = {
    ("spacev", "burst"): ("u116-recal-state-upd-burst", "spacev-on-triviaqa2", "u017-updates-diskann-burst"),
    ("spacev", "gradual"): ("u105-recal-state-upd-gradual", "spacev-on-triviaqa2", "u022-updates-diskann-gradual"),
    ("triviaqa-medrag", "burst"): ("u079-tq250-burst", "triviaqa-triviaqa2", "u079-tq250-burst"),
    ("triviaqa-medrag", "gradual"): ("u083d-tq250-gradual", "triviaqa-triviaqa", "u083d-tq250-gradual"),
}


# original-budget set: SPACEV ReCal and baselines both from the DiskANN rounds u017 (burst) and u022 (gradual)
UPD_ORIG = dict(UPD_STATE)
UPD_ORIG[("spacev", "burst")] = ("u017-updates-diskann-burst", "spacev-on-triviaqa2", "u017-updates-diskann-burst")
UPD_ORIG[("spacev", "gradual")] = ("u022-updates-diskann-gradual", "spacev-on-triviaqa2", "u022-updates-diskann-gradual")
UPD_SET = {"cur": UPD_STATE}


UPD14 = {("burst", s, sd): (U240, "triviaqa-medrag") for s in ("debt", "frozen") for sd in (0, 1)}
UPD14.update({("gradual", "debt", 0): (U241A, "triviaqa3"), ("gradual", "debt", 1): (U241B, "triviaqa3"),
              ("gradual", "frozen", 0): (U241B, "triviaqa3"), ("gradual", "frozen", 1): (U241B, "triviaqa3")})


def upd_recal(sub, cell, sched, stem, seed=0):
    if sub == "triviaqa-medrag" and (sched, stem, seed) in UPD14:
        r, i = UPD14[(sched, stem, seed)]
        return _rj(f"updates {cell} {sched} {stem} s{seed}", f"{P}{r}/{i}/{cell}_upd_{sched}_{stem}_s{seed}/ogreedy.json")
    r, i, _ = UPD_SET["cur"][(sub, sched)]
    return _rj(f"updates {cell} {sched} {stem} s{seed}", f"{P}{r}/{i}/{cell}_upd_{sched}_{stem}_s{seed}/ogreedy.json")


def upd_base(sub, cell, sched, stem):
    r, i, b = UPD_SET["cur"][(sub, sched)]
    return _rj(f"updates {cell} {sched} {stem}", f"{P}{b}/{i}/{cell}_upd_{sched}_{stem}/aker.json")


def _timed_key(cell, b, kind="ours"):
    out = []
    for r, i in LAT13[cell]:
        out.append(f"{P}{r}/{i}/{cell}_b{b:g}_{kind}/ogreedy.json")
    return out


# state-charged timed reruns (Set B). "recal": ReCal timing replaced, alone and baselines as in the original timing
# (the reruns' DiskANN reference is within 3% of it); "session": every method from the rerun session
U146, U131 = "u146-recal-state-timed-spacev", "u131-recal-state-timed-triviaqa"
U213, U219B = "u213-v14-timed-laion", "u219b-v14-timed-triviaqa-b1-retry"
U203, U209, U221, U230 = ("u203-v14-timed-spacev", "u209-v14-timed-medrag", "u221-v14-timed-triviaqa-b2",
                          "u230-v14-timed-triviaqa2-b2")
U223 = "u223-v14-timed-triviaqa-b3"
U157, U158, U159 = "u157-recal-state-timed-medrag4", "u158-recal-state-timed-laion4", "u159-qvcache-retime-medrag"
LAT_STATE = {("spacev-aker-0.6", 0.003): (U146, "spacev", "recal"), ("spacev-aker-0.6", 0.01): (U146, "spacev", "recal"),
             ("spacev-aker-0.6", 0.03): (U146, "spacev", "recal"), ("spacev-aker-0.99", 0.003): (U146, "spacev", "recal"),
             ("spacev-aker-0.99", 0.01): (U146, "spacev", "recal"), ("triviaqa-ip-0.6", 0.003): (U131, "triviaqa", "recal"),
             ("rc-diffusiondb", 0.003): (U158, "laion", "session"), ("rc-diffusiondb", 0.01): (U213, "laion", "recal"),
             ("triviaqa-ip-0.6", 0.01): (U219B, "triviaqa", "recal"), ("spacev-aker-0.6", 0.1): (U203, "spacev", "recal"),
             ("medrag-ip-100k", 0.003): (U209, "medrag", "recal"), ("rc-diffusiondb", 0.03): (U213, "laion", "recal"),
             ("rc-diffusiondb", 0.1): (U213, "laion", "recal"), ("triviaqa-ip-0.6", 0.1): (U221, "triviaqa", "recal"),
             ("triviaqa-ip-0.99", 0.03): (U230, "triviaqa2", "recal"), ("triviaqa-ip-0.99", 0.003): (U230, "triviaqa2", "recal"),
             ("spacev-aker-0.99", 0.03): (U203, "spacev", "recal"), ("spacev-aker-0.99", 0.1): (U203, "spacev", "recal"),
             ("triviaqa-ip-0.6", 0.03): ("u226-v14-timed-triviaqa2-b1", "triviaqa2", "recal"),
             ("triviaqa-ip-0.99", 0.01): (U223, "triviaqa", "recal"), ("triviaqa-ip-0.99", 0.1): (U223, "triviaqa", "recal"),
             ("medrag-ip-100k", 0.0003): (U157, "medrag", "session"), ("medrag-ip-100k", 0.001): (U157, "medrag", "session")}
LAT_QV_RETIME = {("medrag-ip-100k", 0.001): (U159, "medrag")}


def _mean_ms(key):
    x = npget(key)
    return None if x is None else float(np.mean(x)) * 1e3


def _session_latency(cell, b, st):
    """every system from one rerun session, composed with the headline alone-latency pair"""
    r, i, _ = st
    pre = f"{P}{r}/{i}/"
    L, Ld = alone_latency(i, cell)
    res = {"alone": dict(mean=L)}
    d = jget(f"{pre}{cell}_b{b:g}_ours/ogreedy.json")
    if not d:
        missing_file(f"ReCal timed run of {cell} at {b:g}", f"{pre}{cell}_b{b:g}_ours/ogreedy.json")
    USED[f"latency {cell} {b:g}"] = f"{pre}{cell}_b{b:g}_ours/ogreedy.json"
    res["recal"] = _timing_stats(d, Ld)
    res["recal"]["ret"] = log_stats(d["log"])["ret"]
    for key in ("aker", "prox"):
        k = f"{pre}{cell}_b{b:g}_{key}_timed/out/aker.json"
        d = jget(k)
        if not d:
            missing_file(f"{key} timed run of {cell} at {b:g}", k)
        USED[f"latency {key} {cell} {b:g}"] = k
        lg = d["log"]
        ret = sum(e.get("served_retention_backend_sum", e["served_retention_sum"]) for e in lg) / sum(e["served"] for e in lg)
        if unmet(ret):
            _check_absent(cell, b, key)
            res[key + "_unmet"] = ret
        else:
            res[key] = _timing_stats(d, L)
            res[key]["ret"] = ret
    if absent(cell, b, "qvcache"):
        return res
    qr = LAT_QV_RETIME.get((cell, b))
    qpre = f"{P}{qr[0]}/{qr[1]}/" if qr else pre
    k = f"{qpre}{cell}_b{b:g}_qvcache_timed/timed.json"
    d, f = jget(k), jget(f"{qpre}{cell}_b{b:g}_qvcache_timed/final.json")
    if not (d and f):
        missing_file(f"QVCache timed run of {cell} at {b:g}", k, f"{qpre}{cell}_b{b:g}_qvcache_timed/final.json")
    USED[f"latency qvcache {cell} {b:g}"] = k
    Lq = _mean_ms(f"{qpre}{cell}_base_ref/backend_s50_lat.npy") if qr else L
    res["qvcache"] = _timing_stats(d, Lq)
    res["qvcache"]["ret"] = f["retention_mean"]
    # keep the ratio to the session's own alone-latency when the retime is from another session
    res["qvcache"]["mean"] *= L / Lq
    return res


def latency_cell(ds, cell, b):
    """single-client composed mean latency (ms) per system: cache-path time plus miss rate times the alone-latency"""
    st = LAT_STATE.get((cell, b))
    if st and st[2] == "session":
        return _session_latency(cell, b, st)
    L, Ld = alone_latency(ds, cell)
    res = {"alone": dict(mean=L)}
    new = [f"{P}{st[0]}/{st[1]}/{cell}_b{b:g}_ours/ogreedy.json"] if st else []
    d = _rj(f"latency {cell} {b:g}", *new, *_timed_key(cell, b))
    if not d:
        missing_file(f"ReCal timed run of {cell} at {b:g}", *new, *_timed_key(cell, b))
    res["recal"] = _timing_stats(d, Ld)
    res["recal"]["ret"] = log_stats(d["log"])["ret"]
    for key in ("aker", "prox"):
        d, s = baseline_timed(ds, cell, b, key, strict=True)
        if unmet(s["ret"]):
            _check_absent(cell, b, key)
            res[key + "_unmet"] = s["ret"]
        else:
            res[key] = _timing_stats(d, L)
            res[key]["ret"] = s["ret"]
    q = qv_final(cell, b)
    if q is None:
        missing_file(f"QVCache final selection of {cell} at {b:g}", f"{QV_FINAL.get((cell, b))}")
    if not q["meets"]:
        _check_absent(cell, b, "qvcache")
        res["qvcache_unmet"] = q["ret"]
    else:
        d = jget(qv_timed_file(ds, cell, b))
        res["qvcache"] = _timing_stats(d, L)
        res["qvcache"]["ret"] = float(np.mean(d["retention"]))
    return res


def _check_absent(cell, b, system):
    if not absent(cell, b, system):
        raise ValueError(f"{system} at {cell} {b:g} does not meet the target and is not in ABSENT_ON_PURPOSE")


def replay_cell(cell, ds):
    """{arm: (qps, hit)}: v13 replay for ReCal, DiskANN alone and node cache; baseline arms from the old replays (stand)"""
    old = {"spacev": (f"{P}{RERUN_ROUND}/spacev/{cell}_replay_all/replay.json" if cell == "spacev-aker-0.6"
                      else f"{P}p06b-replay/spacev/{cell}_replay_all/replay.json"),
           "laion": f"{P}p06b-replay/laion/{cell}_replay_all/replay.json",
           "medrag": f"{P}p06b-replay/medrag/{cell}_replay_all/replay.json",
           "triviaqa": f"{P}p06e-tq-replay/triviaqa/{cell}_replay_all/replay.json"}[ds]
    out = {}
    r, i, nm = REPLAY13[cell]
    main_key = f"{P}{r}/{i}/{cell}_{nm}/replay.json"
    USED[f"replay {cell}"] = main_key
    for x in _replay_file(f"replay {cell}", main_key):
        out[x["arm"]] = (x["n"] / x["wall_s"], x["hit_rate"])
    best = QV_REPLAY_BEST.get(cell)
    files = ([best] if best else []) + [old]
    if ds == "spacev":
        files.append(f"{P}p40-qv-replay-10pct/spacev/{cell}_replay_qv10/replay.json")
    if ds == "triviaqa":
        files.append(f"{P}p01e-latency/triviaqa/{cell}_replay_ours/replay.json")
    if ds == "medrag":
        files.append(f"{P}p9zza-latency-v6/medrag/{cell}_replay_ours/replay.json")
    for rep in (_replay_file(f"replay {cell}", k) for k in files):
        for x in rep:
            if x["arm"].startswith("qvcache@") and not _qv_arm_current(cell, x):
                REPLAY_MISSING.add((cell, x["arm"]))
                continue
            out.setdefault(x["arm"], (x["n"] / x["wall_s"], x["hit_rate"]))
    REPLAY_MISSING.difference_update({(cell, a) for a in out})
    for key in REPLAY_STATE.get(cell, []):
        for x in _replay_file(f"replay state {cell}", key):
            if x["arm"].startswith("ours@"):
                out[x["arm"]] = (x["n"] / x["wall_s"], x["hit_rate"])
    return out


def _replay_file(what, key):
    d = jget(key)
    if not d:
        missing_file(what, key)
    return d


REPLAY_MISSING = set()
# state-charged ReCal arms (Set B); none, node and baseline arms keep the original replays
REPLAY_STATE = {c: [f"{P}{U146}/spacev/{c}_replay_ours/replay.json"] for c in ("spacev-aker-0.6", "spacev-aker-0.99")}
REPLAY_STATE["medrag-ip-100k"] = [f"{P}{U157}/medrag/medrag-ip-100k_replay_all/replay.json"]
QV_REPLAY_BEST = {"spacev-aker-0.6": f"{P}t08-spacev-qv-replay-best/spacev/spacev-aker-0.6_replay_best/replay.json",
                  "spacev-aker-0.99": f"{P}t08-spacev-qv-replay-best/spacev/spacev-aker-0.99_replay_best/replay.json",
                  "triviaqa-ip-0.99": f"{P}t05-tq-replay-best/triviaqa/triviaqa-ip-0.99_replay_best/replay.json"}


def _qv_arm_current(cell, arm):
    """a QVCache replay arm counts only when it ran the reported setting (same hit rate)"""
    q = qv_final(cell, float(arm["arm"].split("@")[1]))
    return q is None or abs(q["hit"] - arm["hit_rate"]) < 1e-6


_LIVE = {}
OFFLINE = False


def _live(prefix):
    if SOURCE == "snapshot":
        return snap()["listing"].get(prefix, [])
    if prefix not in _LIVE:
        out = []
        if OFFLINE:
            root = CACHE / prefix
            out = sorted(str(f.relative_to(CACHE)) for f in root.rglob("*") if f.is_file()) if root.exists() else []
            _LIVE[prefix] = out
            return out
        for pg in s3().get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
            out += [o["Key"] for o in pg.get("Contents", [])]
        _LIVE[prefix] = out
    return _LIVE[prefix]


def lance_reports():
    """report.json of every LanceDB cell/budget (v13 rounds: SPACEV p99zzs7, LAION pb7, MedRAG p9zzm9, TriviaQA p99zzs8)"""
    import re
    out = []
    for rnd, sub in LANCE13:
        pre = f"{P}{rnd}/{sub}/"
        for k in _live(pre):
            if k.endswith("/report.json"):
                if rnd == LANCE_SUPERSEDED[0] and k[len(pre):].startswith(LANCE_SUPERSEDED[1]):
                    continue
                d = jget(k)
                m = re.search(r"_b([0-9.]+)_report", k[len(pre):].split("/")[0])
                USED[f"lance {k[len(pre):].split('/')[0]}"] = k
                r = dict(round=rnd, sub=sub, key=k.replace(P, ""), budget=float(m.group(1)) if m else None, **d)
                add_normal_only_rule(r)
                out.append(r)
    out = [r for r in out if not (r["cell"] in LANCE_STATE and r["budget"] in (None, SWEEP_B[r["cell"]]))]
    out += [state_lance_report(c) for c in LANCE_STATE]
    for r in out:
        b = r["budget"] if r["budget"] is not None else SWEEP_B[r["cell"]]
        if (r["cell"], b) in LANCE_V14:
            v14_lance_report(r, *LANCE_V14[(r["cell"], b)])
    return out


def add_normal_only_rule(r):
    """every miss costs the session's mean normal query, for every method (replaces max(normal, deep) on sync cells)"""
    r["composed_ms_rule"] = r["cache_ms"] + (1 - r["hit_rate"]) * r["normal_ms"]
    r["speedup_rule"] = r["normal_ms"] / r["composed_ms_rule"]
    r["composed_ms_sync"], r["speedup_sync"] = r["composed_ms_rule"], r["speedup_rule"]
    r["composed_ms_background"], r["speedup_background"] = r["composed_ms_rule"], r["speedup_rule"]
    r["rule"] = "normal"


LANCE_STATE = {"spacev-aker-0.6": ("u161-recal-state-spacev-lance-retry", "spacev"),
               "spacev-aker-0.99": ("u161-recal-state-spacev-lance-retry", "spacev"),
               "medrag-ip-100k": ("u166-recal-state-medrag-lance", "medrag")}


def state_lance_report(cell):
    """state-charged LanceDB run at the sweep budget (u161 SPACEV 1%, u166 MedRAG 0.1%), in the report.json layout"""
    rnd, sub = LANCE_STATE[cell]
    pre = f"{P}{rnd}/{sub}/"
    k = f"{pre}{cell}_R100_lancepq_timed_s0/ogreedy.json"
    d = jget(k)
    USED[f"lance {cell}_b{SWEEP_B[cell]:g}_report"] = k
    alone = jget(f"{pre}{cell}_lance_alone/lance_depth_latency.json")["queries"]
    st = log_stats(d["log"])
    t = d["timing"]
    r = dict(round=rnd, sub=sub, key=k.replace(P, ""), budget=SWEEP_B[cell], cell=cell,
             hit_rate=t["hit_rate_timed"], seeds={"0": dict(hit=st["hit"], recall_of_hits=st["ret"])},
             cache_ms=timing_means(t)[0],
             normal_ms=alone["normal"]["mean_ms"], deep_ms=alone["deep_R100"]["mean_ms"])
    add_normal_only_rule(r)
    return r


U203_LANCE, U213_LANCE = "u203-v14-timed-spacev", "u213-v14-timed-laion"
# state-counted v14 timed runs: ReCal's hit and cache-path time; LanceDB alone (normal_ms) stays with the report replaced
LANCE_V14 = {}
for _c, _i in (("spacev-aker-0.6", "spacev"), ("spacev-aker-0.99", "spacev"), ("triviaqa-ip-0.6", "triviaqa-spacev"),
               ("triviaqa-ip-0.99", "triviaqa-spacev")):
    LANCE_V14[(_c, 0.01)] = (U203_LANCE, _i, f"{_c}_R100_lancepq_timed_s0")
    LANCE_V14[(_c, 0.1)] = (U203_LANCE, _i, f"{_c}_b0.1_R100_lancepq_timed_s0")
LANCE_V14[("rc-diffusiondb", 0.01)] = (U213_LANCE, "laion", "rc-diffusiondb_R100_lancepq_timed_s0")
LANCE_V14[("rc-diffusiondb", 0.1)] = (U213_LANCE, "laion", "rc-diffusiondb_b0.1_R100_lancepq_timed_s0")


def v14_lance_report(r, rnd, inst, run):
    k = f"{P}{rnd}/{inst}/{run}/ogreedy.json"
    d = jget(k)
    t = d["timing"]
    st = log_stats(d["log"])
    USED[f"lance {run}"] = k
    r.update(round=rnd, sub=inst, key=k.replace(P, ""), hit_rate=t["hit_rate_timed"], cache_ms=timing_means(t)[0],
             seeds={"0": dict(hit=st["hit"], recall_of_hits=st["ret"])})
    add_normal_only_rule(r)


SCALE13 = {("0.6", "0.01"): ["p99zzs5-v13-scaling06-small", "p99-v6-scaling"], ("0.6", "0.1"): ["p99zzs5-v13-scaling06-small", "p99zzsi-v13-scaling06-100m10-30m10"],
           ("0.99", "0.01"): ["p99zzs1d-v6-scaling099", "p94a-v6-clearing-030m099", "p95d2-v6-seeds12-030m099"], ("0.99", "0.1"): ["p99zzs1d-v6-scaling099", "p99zzsh-v6-scaling099-100m10"]}


SCALE_FULL_INST = {1_000_000: "spacev-on-triviaqa", 3_000_000: "spacev-on-laion", 30_000_000: "spacev-on-spacev",
                   100_000_000: "spacev-on-spacev"}
SCALE_HEADLINE_N = 10_000_000


def scale_recal_runs(w, b, n):
    """per-seed (hit, recall) of ReCal: the headline runs at 10M, the scale-full-runs outputs (u083b, u088, u087, u086) elsewhere"""
    cell = f"spacev-aker-{w}"
    if n == SCALE_HEADLINE_N:
        return [(r["hit"], r["ret"]) for r in recal_untimed("spacev", cell, float(b))]
    out = []
    st = STATE_SCALE.get((n, b)) or STATE_SCALE_EXTRA.get((n, b, w))
    if st:
        for r in state_seeds(f"scaling {cell}-n{n} {b}", st[0], st[1], f"{cell}-n{n}_b{b}"):
            out.append((r["hit"], r["ret"]))
        return out
    for s in range(3):
        key = f"{P}scale-full-runs/{SCALE_FULL_INST[n]}/{cell}-n{n}_b{b}_s{s}/ogreedy.json"
        d = jget(key)
        if d:
            USED[f"scaling {cell}-n{n} {b} s{s}"] = key
            st = log_stats(d["log"])
            out.append((st["hit"], st["ret"]))
    return out


def scale_point(tech, w, b, n, raw=False):
    """(hit, recall of hits): ReCal = mean of 3 seeds; Aker/Proximity+ = best passing run within 1.01x of the budget
    (10M: the headline runs, SPACEV 0.6 10% from the pbc7b rerun; other sizes: scale_pick over the stored tuning runs)"""
    if tech == "ours":
        runs = scale_recal_runs(w, b, n)
        return (float(np.mean([r[0] for r in runs])), float(np.mean([r[1] for r in runs]))) if runs else None
    if n == SCALE_HEADLINE_N:
        _, st = baseline_timed("spacev", f"spacev-aker-{w}", float(b), tech)
        d = (st["hit"], st["ret"]) if st else None
    else:
        import scale_pick
        pk = scale_pick.pick(w, b, n, tech)
        USED[f"scaling {tech} spacev-aker-{w}-n{n} {b}"] = pk["key"]
        d = (pk["hit"], pk["ret"])
    if not d or (unmet(d[1]) and not raw):
        return None
    return d


def pre_v13_report():
    """(tag, key, commit, is_v13) for every ReCal source read so far"""
    import subprocess
    out = []
    cache = {}
    for tag, key in sorted(USED.items()):
        folder = key.rsplit("/", 1)[0]
        job = None
        for f in (folder, folder.rsplit("/", 1)[0]):
            job = jget(f + "/job.json")
            if job:
                break
        c = (job or {}).get("git_commit", "")[:7]
        if c not in cache:
            cache[c] = bool(c) and subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), "merge-base", "--is-ancestor",
                                                   "c034c67", c], capture_output=True).returncode == 0
        out.append((tag, key.replace(P, ""), c, cache[c]))
    return out
