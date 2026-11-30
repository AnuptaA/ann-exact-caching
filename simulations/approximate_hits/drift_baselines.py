#!/usr/bin/env python3
"""Baselines on the drift streams (11-27): the authors' Aker (adaptive thresholds, initial threshold exposed), Proximity+ (Aker's fixed
global threshold) and the official QVCache (deterministic build) on the same four drift streams as ours (drift_v5: SPACEV Zipf 0.6
multishift; TriviaQA Zipf 0.6, LAION-Prompts and MedRAG 100K shift), with the same cache size, warm-up and backend answers (DiskANN,
the drift runs' --backend-file; retention = share of the backend's top-10 returned, as for ours). Each baseline keeps the setting tuned
on the stationary trace at that cache size (the headline rule: best hit rate with retention >= 0.89; Aker / Proximity+ from
results/aker_v2, QVCache from results/qvcache_det/<w>/b<b>/final.json), as ours keeps its single configuration.

Output (results/drift_base/<w>/<stream>/):
  aker.json, prox.json      eval_aker_real.py result: per-batch log in the simulator's format (after the warm-up), summary
  qvcache/runs/qv.json      qv_real.py result (--timed: per-request cache-path ms), qvcache/runs/qv.perq.npz (per-request hits,
                            retention, ms over the whole stream)

  python3 simulations/approximate_hits/drift_baselines.py run [--aker-cores 56,57] [--qv-cpuset 44-59]
  python3 simulations/approximate_hits/drift_baselines.py summary
"""
import os
import re
import sys
import json
import argparse
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np

REPO = Path("/local/home/jialind/ann-exact-caching")
RES = REPO / "simulations/approximate_hits/results"
OUT = RES / "drift_base"
HOME = Path.home()
B = f"{HOME}/third_party/boost-install/lib:{HOME}/third_party/faiss-install/lib64"
QV = Path(os.environ.get("QV_DIR", f"{HOME}/third_party/qvcache-det"))
CELLS = [("spacev-aker-0.6", "multishift"), ("triviaqa-ip-0.6", "shift"), ("rc-diffusiondb", "shift"), ("medrag-ip-100k", "shift")]
T, TOL = 0.9, 0.01


def drift_args(w, st):
    """the recorded arguments of our drift run on this stream (budget, warm-up, backend answers)"""
    for f in (RES / "drift_v5_timed" / w / st / "none_s0" / "ogreedy.json", RES / "drift_v4_timed" / w / st / "base1_s0" / "ogreedy.json"):
        if f.exists():
            return json.loads(f.read_text())["args"]
    raise FileNotFoundError(f"no drift run for {w} {st}")


def aker_settings(w, b, target=None, root="aker_v2"):
    """{'aker': (series, x, hit, ret), 'prox': ...}: per mode the best hit rate with retention >= T - TOL (none: highest retention).
    11-30: target = another promised recall (T sweep; default T = 0.9); root = the tuning runs' folder (vary k: aker_v2_k<k>)"""
    t_ = T if target is None else float(target)
    d = RES / root / w / f"trace_b{b:g}"
    cand = {"aker": [], "prox": []}
    for f in sorted(d.glob("*.json")):
        m = re.match(r"(prox|init_at[0-9.]+)_([0-9.e-]+)$", f.stem)
        if not m:
            continue
        try:
            s = json.loads(f.read_text())["summary"]
        except Exception:
            continue
        cand["prox" if m.group(1) == "prox" else "aker"].append((m.group(1), float(m.group(2)), s["hit_rate"], s["retention_vs_backend"]))
    out = {}
    for mode, cs in cand.items():
        ok = [c for c in cs if c[3] >= t_ - TOL]
        if cs:
            out[mode] = max(ok, key=lambda c: c[2]) if ok else max(cs, key=lambda c: c[3])
    return out


def run_aker(w, st, mode, setting, core):
    a = drift_args(w, st)
    out = OUT / w / st / f"{mode}.json"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    series, x = setting[0], setting[1]
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=str(REPO))
    cmd = [".venv-ann/bin/python", "-u", "simulations/approximate_hits/aker_real/eval_aker_real.py", "--prep", a["prep"],
           "--budget", str(a["budget"]), "--delta", "0", "--stream", st, "--warmup", str(a["warmup"]),
           "--backend-file", a["backend_file"], "--backend-target", str(a.get("backend_target", "0.95")), "--out", str(out)]
    if series == "prox":
        env["LD_LIBRARY_PATH"] = f"{HOME}/third_party/aker_prox/build/lib:{B}"
        cmd += ["--prox-frac", str(x)]
    else:
        env["LD_LIBRARY_PATH"] = f"{HOME}/third_party/aker_init/build/lib:{B}"
        env["AKER_SHIM"] = "libakershim_init.so"
        env["AKER_INIT_FRAC"] = str(x)
        cmd += ["--alpha-tighten", series.split("at")[1], "--alpha-loosen", "1.1"]
    with open(out.with_suffix(".log"), "w") as lf:
        subprocess.run(["taskset", "-c", str(core)] + cmd, cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT)


def qv_cell(w, st):
    """cell directory for qv_real.py: the stationary cell's database, queries and PCA sample; the drift stream; the backend answers"""
    a = drift_args(w, st)
    b = float(a["budget"])
    src = RES / "qvcache_det" / w / f"b{b:g}"
    base = json.loads((src / "cell.json").read_text()) if (src / "cell.json").exists() else \
        json.loads((RES / "qvcache_real" / w / f"b{b:g}" / "cell.json").read_text())
    d = OUT / w / st / "qvcache"
    (d / "runs").mkdir(parents=True, exist_ok=True)
    stream = np.load(REPO / a["prep"] / "streams.npz")[st]
    np.save(d / "stream.npy", stream)
    ans = np.load(REPO / a["backend_file"])[f"answer_{a.get('backend_target', '0.95')}"]
    np.save(d / "top_backend.npy", np.ascontiguousarray(ans))
    if (src / "base_pca100k.bin").exists() and not (d / "base_pca100k.bin").exists():
        os.link(src / "base_pca100k.bin", d / "base_pca100k.bin")       # the same PCA sample as the tuned runs
    rel = lambda p: "/ann/" + str(Path(p).relative_to(REPO))
    cell = dict(base, stream=rel(d / "stream.npy"), top=rel(d / "top_backend.npy"), warmup=int(a["warmup"]),
                budget=int(round(b * base["n_db"])), budget_frac=b, drift_stream=st)
    (d / "cell.json").write_text(json.dumps(cell, indent=1))
    fin = json.loads((src / "final.json").read_text())
    full = json.loads((src / "runs" / f"full_{fin['setting']}.json").read_text())["args"]
    return d, fin["setting"], full


def run_qv(w, st, cpuset):
    d, setting, args = qv_cell(w, st)
    if (d / "runs" / "qv.json").exists():
        return
    extra = ["--D", str(args["D"]), "--mini", str(args["mini"]), "--p", str(args["p"]), "--pca-dim", str(args["pca_dim"]),
             "--buckets", str(args["buckets"]), "--memory-L", str(args.get("memory_L", 128)),
             "--strategy", args.get("strategy", "SEQUENTIAL_LRU_ADAPTIVE"), "--det", "--timed"]
    cmd = ["docker", "run", "--rm", "--cpuset-cpus", cpuset, "-e", "QV_PCA_SAMPLE_RATE=10", "--network", "none",
           "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{QV}:/qv", "-v", f"{REPO}:/ann:ro", "-v", f"{d}:/out", "-w", "/out",
           "qvcache-vldb26", "python3.10", "/ann/simulations/approximate_hits/qv_real.py", "--cell", "/out/cell.json",
           "--out", "/out/runs/qv.json"] + extra
    (d / "setting.txt").write_text(setting + "\n")
    with open(d / "runs" / "qv.log", "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)


def per_batch_qv(d, warm, batch=1000):
    z = np.load(d / "runs" / "qv.perq.npz")
    hits, ret, ms = z["hits"], z["ret"], z["dt_ms"]
    rows = []
    for s in range(warm, len(hits), batch):
        h = hits[s:s + batch]
        rows.append({"t": s + len(h), "n": int(len(h)), "served": int(h.sum()), "served_retention_sum": float(ret[s:s + batch][h].sum()),
                     "ms": float(ms[s:s + batch].mean())})
    return rows


def summary():
    for w, st in CELLS:
        a = drift_args(w, st)
        print(f"== {w} {st} (budget {a['budget']}, warm-up {a['warmup']})")
        for mode in ("aker", "prox"):
            f = OUT / w / st / f"{mode}.json"
            if f.exists():
                r = json.loads(f.read_text())
                s = r["summary"]
                print(f"  {mode:8s} hit {100 * s['hit_rate']:.1f}% ret {s['retention_vs_backend']:.3f}  ({r['args'].get('prox_frac') or os.path.basename(str(r['args'].get('out')))})")
        d = OUT / w / st / "qvcache"
        if (d / "runs" / "qv.json").exists():
            r = json.loads((d / "runs" / "qv.json").read_text())
            print(f"  qvcache  hit {100 * r['hit_rate']:.1f}% ret {r['retention']:.3f}  ({(d / 'setting.txt').read_text().strip()})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary", "settings"])
    ap.add_argument("--aker-cores", default="56,57")
    ap.add_argument("--qv-cpuset", default="44-59")
    ap.add_argument("--only", choices=["aker", "qv"], default=None)
    a = ap.parse_args()
    if a.cmd == "summary":
        return summary()
    if a.cmd == "settings":
        for w, st in CELLS:
            b = float(drift_args(w, st)["budget"])
            print(w, st, b, aker_settings(w, b))
        return
    jobs = []
    if a.only in (None, "aker"):
        for w, st in CELLS:
            b = float(drift_args(w, st)["budget"])
            for mode, s in aker_settings(w, b).items():
                jobs.append(("aker", w, st, mode, s))
    if a.only in (None, "qv"):
        jobs += [("qv", w, st, None, None) for w, st in CELLS]
    cores = [int(c) for c in a.aker_cores.split(",")]
    import threading
    lock = threading.Lock()

    def do(j):
        if j[0] == "qv":
            return run_qv(j[1], j[2], a.qv_cpuset)
        with lock:
            c = cores.pop(0)
        try:
            run_aker(j[1], j[2], j[3], j[4], c)
        finally:
            with lock:
                cores.append(c)
    n_aker = sum(j[0] == "aker" for j in jobs)
    with ThreadPoolExecutor(len(cores)) as ex_a, ThreadPoolExecutor(4) as ex_q:
        fs = [(ex_q if j[0] == "qv" else ex_a).submit(do, j) for j in jobs]
        for f in fs:
            f.result()
    print(f"done: {n_aker} Aker / Proximity+ runs, {len(jobs) - n_aker} QVCache runs", flush=True)
    summary()


if __name__ == "__main__":
    main()
