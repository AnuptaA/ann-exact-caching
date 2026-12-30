"""Local cache and loaders for the final results (read-only against S3)."""
import json
import os
from pathlib import Path

import boto3
import numpy as np

BUCKET = os.environ["RECAL_BUCKET"]
CACHE = Path(__file__).resolve().parent / "cache" / "obj"
_s3 = None


def s3():
    global _s3
    if _s3 is None:
        _s3 = boto3.client("s3")
    return _s3


def fetch(key):
    dst = CACHE / key
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            s3().download_file(BUCKET, key, str(dst))
        except Exception:
            return None
    return dst


def jget(key):
    p = fetch(key)
    return json.loads(p.read_text()) if p else None


def npget(key):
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


def recal_untimed(ds, cell, b):
    out = []
    for s in range(3):
        d = jget(f"{P}p02-headline/{ds}/{cell}_b{b:g}_s{s}/ogreedy.json")
        if d:
            out.append(log_stats(d["log"]))
    return out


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


def baseline_timed(ds, cell, b, mode):
    rnd = "p62-aker-newbudgets" if is_newb(ds, b) else AKER_ROUND[ds]
    d = jget(f"{P}{rnd}/{ds}/{cell}_b{b:g}_{mode}_timed/out/aker.json")
    return (d, log_stats(d["log"])) if d else (None, None)


QV_FINAL = {}
for _b in (0.003, 0.01, 0.03, 0.1):
    QV_FINAL[("rc-diffusiondb", _b)] = f"{P}p04-qvcache/laion/rc-diffusiondb_b{_b:g}_final/final.json"
for _b in (0.0003, 0.001, 0.003):
    QV_FINAL[("medrag-ip-100k", _b)] = f"{P}p04-qvcache/medrag/medrag-ip-100k_b{_b:g}_final/final.json"
QV_FINAL[("spacev-aker-0.6", 0.01)] = f"{P}p04-qvcache/spacev/spacev-aker-0.6_b0.01_final/final.json"
QV_FINAL[("spacev-aker-0.6", 0.1)] = f"{P}p04-qvcache/spacev/spacev-aker-0.6_b0.1_final/final.json"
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


def alone_latency(ds, cell):
    """(top-10 alone latency, deep-list alone latency) in ms from the p01e base step"""
    pre = f"{P}p01e-latency/{ds}/{cell}_base/"
    return (float(np.mean(npget(pre + "backend_s50_lat.npy"))) * 1e3,
            float(np.mean(npget(pre + "backend_deep_lat.npy"))) * 1e3)


NODE_ROUNDS = ("p01e-latency", "p63-latency-newbudgets", "p9zj-newbudgets-v6-tq")


def node_latency(ds, cell, b):
    """mean top-10 latency (ms) of DiskANN with the whole budget b as node cache (timed on a 1,600-query sample)"""
    for r in NODE_ROUNDS:
        key = f"{P}{r}/{ds}/{cell}_b{b:g}_node/backend_s50_lat.npy"
        x = npget(key)
        if x is not None:
            USED[f"node {cell} {b:g}"] = key
            return float(np.mean(x)) * 1e3
    return None


def _timing_stats(d, miss_ms):
    t = d["timing"]
    hit = np.asarray(t["hit"], bool)
    dt = np.asarray(t["dt_ms"], float)
    return dict(mean=float(dt.mean() + (1 - hit.mean()) * miss_ms), dt=float(dt.mean()), hit=float(hit.mean()))


def qv_timed_file(ds, cell, b):
    pre = f"{P}qvcache-timed/{ds}/{cell}_b{b:g}/"
    for k in _keys():
        if k.startswith(pre) and k.endswith(".json"):
            return k
    if b in NEWB:
        return next((k for k in _live(pre) if k.endswith(".json")), None)
    return None


def latency_cell(ds, cell, b):
    """single-client composed mean latency (ms) per system: cache-path time plus miss rate times the alone-latency"""
    L, Ld = alone_latency(ds, cell)
    res = {"alone": dict(mean=L)}
    d = jget(f"{P}p01e-latency/{ds}/{cell}_b{b:g}_ours/ogreedy.json")
    if d:
        res["recal"] = _timing_stats(d, Ld)
        res["recal"]["ret"] = log_stats(d["log"])["ret"]
    for key in ("aker", "prox"):
        d, s = baseline_timed(ds, cell, b, key)
        if d and unmet(s["ret"]):
            res[key + "_unmet"] = s["ret"]
        elif d:
            res[key] = _timing_stats(d, L)
            res[key]["ret"] = s["ret"]
    q = qv_final(cell, b)
    if q and not q["meets"]:
        res["qvcache_unmet"] = q["ret"]
    k = qv_timed_file(ds, cell, b) if (q is None or q["meets"]) else None
    if k:
        d = jget(k)
        res["qvcache"] = _timing_stats(d, L)
        res["qvcache"]["ret"] = float(np.mean(d["retention"]))
    return res


def replay_cell(cell, ds):
    """{arm: (qps, hit)} with qps = n / wall_s; arms such as ours@0.01, none"""
    src = {"spacev": f"{P}p06b-replay/spacev/{cell}_replay_all/replay.json",
           "laion": f"{P}p06b-replay/laion/{cell}_replay_all/replay.json",
           "medrag": f"{P}p06b-replay/medrag/{cell}_replay_all/replay.json",
           "triviaqa": f"{P}p06e-tq-replay/triviaqa/{cell}_replay_all/replay.json"}[ds]
    out = {}
    for rep in [jget(src)] + ([jget(f"{P}p40-qv-replay-10pct/spacev/{cell}_replay_qv10/replay.json")] if ds == "spacev" else []):
        for x in rep or []:
            out.setdefault(x["arm"], (x["n"] / x["wall_s"], x["hit_rate"]))
    return out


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


def recal_t(ds, cell, t):
    b = SWEEP_B[cell]
    if abs(t - 0.9) < 1e-9:
        return recal_run(f"{P}p02-headline/{ds}/{cell}_b{b:g}_s0/ogreedy.json")
    return recal_run(f"{P}p07-tsweep/{P07_DIR[ds]}/{cell}_T{t:g}_s0/ogreedy.json")


def recal_k(ds, cell, k):
    b = SWEEP_B[cell]
    if k == 10:
        return recal_run(f"{P}p02-headline/{ds}/{cell}_b{b:g}_s0/ogreedy.json")
    if ds not in P09_DIR:
        return None
    return recal_run(f"{P}p09-vark/{P09_DIR[ds]}/{cell}_k{k}_s0/ogreedy.json")


def aker_variant(ds, cell, mode, suffix):
    """Aker/Proximity+ run of a T or k variant (T0.8, k5, ...) at the sweep budget; TriviaQA from triviaqa2's untimed runs"""
    b = SWEEP_B[cell]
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


def qv_variant(ds, cell, t=None, k=None):
    """QVCache final of a T or k variant; a reselect file (p38) replaces the original T file"""
    b = SWEEP_B[cell]
    if t is not None and abs(t - 0.9) < 1e-9 or (t is None and k == 10):
        d = jget(QV_FINAL[(cell, b)])
        src = QV_FINAL[(cell, b)]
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


def lance_reports():
    """report.json of every LanceDB cell/budget (LAION p13, MedRAG and SPACEV p13b, TriviaQA p37)"""
    out = []
    for rnd, sub in LANCE_SRC:
        pre = f"{P}{rnd}/{sub}/"
        for k in _keys():
            if k.startswith(pre) and k.endswith("/report.json"):
                d = jget(k)
                name = k[len(pre):].split("/")[0]
                bm = None
                import re
                m = re.search(r"_b([0-9.]+)_report", name)
                bm = float(m.group(1)) if m else None
                out.append(dict(round=rnd, sub=sub, key=k.replace(P, ""), budget=bm, **d))
    return out


SCALE_NS = (1_000_000, 3_000_000, 10_000_000, 30_000_000, 100_000_000)


def scale_point(tech, w, b, n, raw=False):
    """(hit, recall of hits) of a SPACEV prefix run: ReCal p17a (10M Zipf 0.99 from the p17b rerun), Aker/Proximity+ p18b"""
    cell = f"spacev-aker-{w}-n{n}"
    if tech == "ours":
        rnd = "p17b-scale-ours-rerun" if (w == "0.99" and n == 10_000_000) else "p17a-scale-ours"
        d = jget(f"{P}{rnd}/spacev/{cell}_b{b}_s0/ogreedy.json")
        if not d:
            return None
        s = log_stats(d["log"])
        return s["hit"], s["ret"]
    d = jget(f"{P}p18b-scale-aker/spacev/{cell}_b{b}_select/aker_{cell}_b{b}_T0.9_k10.json")
    if not d:
        return None
    if unmet(d[tech]["ret"]) and not raw:
        return None
    return d[tech]["hit"], d[tech]["ret"]


ABL_ARMS = ["nodebt", "noshell", "ballk", "bestball", "nocal", "nocalib", "oracle", "exact", "sq4"]
ABL_LABEL = {"final": "final", "nodebt": "no budget", "noshell": "no shells", "ballk": "balls of K",
             "bestball": "best ball", "nocal": "no recal.", "nocalib": "no calib.", "oracle": "oracle",
             "exact": "exact", "sq4": "4-bit"}


def ablation_run(ds, cell, arm):
    """final preset from p02 (seed 0); arms from p10 (SPACEV/MedRAG nodebt, noshell, nocal, sq4; TriviaQA all) or p10b"""
    if arm == "final":
        b = SWEEP_B[cell]
        return recal_run(f"{P}p02-headline/{ds}/{cell}_b{b:g}_s0/ogreedy.json")
    cands = []
    p10dir = {"spacev": "spacev", "medrag": "medrag", "triviaqa": "triviaqa-medrag"}.get(ds)
    if p10dir:
        cands.append(f"{P}p10-ablations/{p10dir}/{cell}_{arm}_s0/ogreedy.json")
    cands.append(f"{P}p10b-ablations/{ds}/{cell}_{arm}_s0/ogreedy.json")
    for k in cands:
        r = recal_run(k)
        if r:
            r["src"] = k.replace(P, "")
            return r
    return None


SENS = {"batch": ("batch", "1000", "500", "2000"), "window": ("calibration window (cal_span)", "20000", "10000", "40000"),
        "centers": ("centers probed (core_ball_m)", "64", "32", "128"), "scoreballs": ("score balls (n_balls)", "3", "2", "6"),
        "freeball": ("free-memory ball size (og_admit_all)", "20", "10", "40")}
P20_DIR = {"spacev": "spacev", "laion": "laion", "medrag": "medrag", "triviaqa": "triviaqa-medrag"}
SENS_B = SWEEP_B


def sens_run(ds, cell, const, side):
    return recal_run(f"{P}p20-sensitivity/{P20_DIR[ds]}/{cell}_{const}_{side}_s0/ogreedy.json")


P21_DIR = {"spacev": "spacev", "laion": "laion", "medrag": "medrag", "triviaqa": "triviaqa-medrag"}
P21_STREAM = {"spacev": "shift"}


def p21_run(ds, cell, variant):
    stream = P21_STREAM.get(ds, "multishift")
    return jget(f"{P}p21-drift-extra/{P21_DIR[ds]}/{cell}_{stream}_{variant}_s0/ogreedy.json")


def p21_unservable(ds, cell):
    return jget(f"{P}p21-drift-extra/{P21_DIR[ds]}/{cell}_unservable_ours_s0/report.json")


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
           ("p99zzs8-v13-tq-lance-spacev", "triviaqa-spacev")]


def head_key(cell, b, s):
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


def recal_t(ds, cell, t):
    b = SWEEP_B[cell]
    if abs(t - 0.9) < 1e-9:
        return headline_s0(cell, b)
    r, i = TSW13[cell]
    return _run(f"tsweep {cell} T{t:g}", f"{P}{r}/{i}/{cell}_T{t:g}_s0/ogreedy.json")


def recal_k(ds, cell, k):
    b = SWEEP_B[cell]
    if k == 10:
        return headline_s0(cell, b)
    if cell not in VARK13:
        return None
    r, i = VARK13[cell]
    return _run(f"vark {cell} k{k}", f"{P}{r}/{i}/{cell}_k{k}_s0/ogreedy.json")


ABL_ARMS = ["nodebt", "noshell", "ballk", "bestball", "nocal", "nocalib", "oracle", "exact"]
ABL_LABEL = {"final": "final", "nodebt": "no budget B", "noshell": "no shells", "ballk": "size K only",
             "bestball": "best ball", "nocal": "no recal.", "nocalib": "no calib.", "oracle": "oracle",
             "exact": "exact", "sq4": "4-bit"}


NOSHELL13 = {c: ("pbc2-v13-noshell-true", i) for c, i in (("spacev-aker-0.6", "spacev"), ("spacev-aker-0.99", "spacev"), ("rc-diffusiondb", "laion"), ("medrag-ip-100k", "medrag"), ("triviaqa-ip-0.6", "triviaqa2"), ("triviaqa-ip-0.99", "triviaqa2"))}
EXACT13 = {"rc-diffusiondb": ("pbc1-v13-exact-backend", "laion"), "medrag-ip-100k": ("pbc1-v13-exact-backend", "medrag"),
           "triviaqa-ip-0.6": ("pbc1-v13-exact-backend", "triviaqa2"), "triviaqa-ip-0.99": ("pbc1-v13-exact-backend", "triviaqa2")}


def ablation_run(ds, cell, arm):
    """arms from the v13 ablation round; the oracle (no budget B) from the oracle round where one exists"""
    if arm == "final":
        return headline_s0(cell, SWEEP_B[cell])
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


def sens_run(ds, cell, const, side):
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


def upd_recal(sub, cell, sched, stem):
    r, i = UPD13[sub]
    return _rj(f"updates {cell} {sched} {stem}", f"{P}{r}/{i}/{cell}_upd_{sched}_{stem}_s0/ogreedy.json")


def _timed_key(cell, b, kind="ours"):
    out = []
    for r, i in LAT13[cell]:
        out.append(f"{P}{r}/{i}/{cell}_b{b:g}_{kind}/ogreedy.json")
    return out


def latency_cell(ds, cell, b):
    """single-client composed mean latency (ms) per system: cache-path time plus miss rate times the alone-latency"""
    L, Ld = alone_latency(ds, cell)
    res = {"alone": dict(mean=L)}
    d = _rj(f"latency {cell} {b:g}", *_timed_key(cell, b))
    if d:
        res["recal"] = _timing_stats(d, Ld)
        res["recal"]["ret"] = log_stats(d["log"])["ret"]
    for key in ("aker", "prox"):
        d, s = baseline_timed(ds, cell, b, key)
        if d and unmet(s["ret"]):
            res[key + "_unmet"] = s["ret"]
        elif d:
            res[key] = _timing_stats(d, L)
            res[key]["ret"] = s["ret"]
    q = qv_final(cell, b)
    if q and not q["meets"]:
        res["qvcache_unmet"] = q["ret"]
    k = qv_timed_file(ds, cell, b) if (q is None or q["meets"]) else None
    if k:
        d = jget(k)
        res["qvcache"] = _timing_stats(d, L)
        res["qvcache"]["ret"] = float(np.mean(d["retention"]))
    return res


def replay_cell(cell, ds):
    """{arm: (qps, hit)}: v13 replay for ReCal, DiskANN alone and node cache; baseline arms from the old replays (stand)"""
    old = {"spacev": f"{P}p06b-replay/spacev/{cell}_replay_all/replay.json",
           "laion": f"{P}p06b-replay/laion/{cell}_replay_all/replay.json",
           "medrag": f"{P}p06b-replay/medrag/{cell}_replay_all/replay.json",
           "triviaqa": f"{P}p06e-tq-replay/triviaqa/{cell}_replay_all/replay.json"}[ds]
    out = {}
    r, i, nm = REPLAY13[cell]
    for x in _rj(f"replay {cell}", f"{P}{r}/{i}/{cell}_{nm}/replay.json") or []:
        out[x["arm"]] = (x["n"] / x["wall_s"], x["hit_rate"])
    srcs = [jget(old)] + ([jget(f"{P}p40-qv-replay-10pct/spacev/{cell}_replay_qv10/replay.json")] if ds == "spacev" else [])
    for rep in srcs:
        for x in rep or []:
            out.setdefault(x["arm"], (x["n"] / x["wall_s"], x["hit_rate"]))
    return out


_LIVE = {}


def _live(prefix):
    if prefix not in _LIVE:
        out = []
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
                d = jget(k)
                m = re.search(r"_b([0-9.]+)_report", k[len(pre):].split("/")[0])
                USED[f"lance {k[len(pre):].split('/')[0]}"] = k
                r = dict(round=rnd, sub=sub, key=k.replace(P, ""), budget=float(m.group(1)) if m else None, **d)
                # a miss cannot cost less than a normal query: normal and deep are timed separately, so deep < normal is noise
                miss = max(r["normal_ms"], r["deep_ms"])
                r["composed_ms_sync"] = r["cache_ms"] + (1 - r["hit_rate"]) * miss
                r["speedup_sync"] = r["normal_ms"] / r["composed_ms_sync"]
                if r["rule"] == "sync":
                    r["composed_ms_rule"], r["speedup_rule"] = r["composed_ms_sync"], r["speedup_sync"]
                out.append(r)
    return out


SCALE13 = {("0.6", "0.01"): ["p99zzs5-v13-scaling06-small", "p99-v6-scaling"], ("0.6", "0.1"): ["p99zzs5-v13-scaling06-small", "p99zzsi-v13-scaling06-100m10-30m10"],
           ("0.99", "0.01"): ["p99zzs1d-v6-scaling099", "p94a-v6-clearing-030m099", "p95d2-v6-seeds12-030m099"], ("0.99", "0.1"): ["p99zzs1d-v6-scaling099", "p99zzsh-v6-scaling099-100m10"]}


def scale_point(tech, w, b, n, raw=False):
    """(hit, recall of hits): ReCal = mean of 3 seeds from the v13 scaling rounds; Aker/Proximity+ from p18b (stand)"""
    cell = f"spacev-aker-{w}-n{n}"
    if tech == "ours":
        hs, rs = [], []
        for s in range(3):
            d = _rj(f"scaling {cell} {b} s{s}", *[f"{P}{r}/spacev/{cell}_b{b}_s{s}{sfx}/ogreedy.json" for r in SCALE13[(w, b)] for sfx in ("", "_on")])
            if d:
                st = log_stats(d["log"])
                hs.append(st["hit"])
                rs.append(st["ret"])
        return (float(np.mean(hs)), float(np.mean(rs))) if hs else None
    d = jget(f"{P}p18b-scale-aker/spacev/{cell}_b{b}_select/aker_{cell}_b{b}_T0.9_k10.json")
    if not d:
        return None
    if unmet(d[tech]["ret"]) and not raw:
        return None
    return d[tech]["hit"], d[tech]["ret"]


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
