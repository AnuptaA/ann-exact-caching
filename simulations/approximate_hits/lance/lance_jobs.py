#!/usr/bin/env python3
"""LanceDB on S3 as the backend (12-02): job lines for the timed runs, the QVCache cells and the replays, on the 20 cells of the
pgvector set. Each run is the pgvector-backed run of the cell (pg_v9: v9, automatic ef2) with only the backend changed: labels
against LanceDB's answers (lance_backend.py answers: backends/<w>-lance/lance.npz, target 0.95), every miss charged LanceDB's
measured single-client latency (timing_v6/<w>-lance: limit 10 for the others, ours' miss query at its cache depth R for ours).
Unlike S3 Vectors, LanceDB returns deep lists of any length, so ours keeps the cell's R and ball size.

  timed   ours -> results/lance_v9/<w>/<b>/timed; Aker, Proximity+ (their tuned settings, as with pgvector) -> results/lance_aker/<w>/<b>
          -> /tmp/mx/lance_timed.txt
  qv      QVCache cells results/qvcache_det_lance/<w>/b<b> (the pgvector cell with top = LanceDB's answers, same setting) and
          /tmp/mx/lance_qv.sh (timed run + fetch counts)
  replay  one replay per cell against the live tables: none, ours, aker, proximity, qvcache_official; 16 clients, 8 backend
          processes, 8 cache workers, the last 10,000 queries of each stream -> /tmp/mx/replay_lance.txt
          (results/throughput/replay_lance_<w>_b<b>.json); run with a Python that has lancedb (/dev/shm/venv-lance)

  python3 simulations/approximate_hits/lance/lance_jobs.py timed|qv|replay [--cpus 32-47,80-95]
"""
import os
import sys
import json
import glob
import shutil
import argparse
import subprocess
from pathlib import Path

import numpy as np

RES = "simulations/approximate_hits/results"
HOME = str(Path.home())
LANCE_PY = "/dev/shm/venv-lance/bin/python"


def cells():
    return sorted((f.split("/")[-4], f.split("/")[-3]) for f in glob.glob(f"{RES}/pg_v9/*/b*/timed/ogreedy.json")
                  if Path(f"{RES}/backends/{f.split('/')[-4]}-lance/lance.json").exists())


def cmd(src, sets):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in sets], [])
    return subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()


def wrap(c, out):
    return f"mkdir -p {out} && [ -f {out}/DONE ] || {{ {c} > {out}/log.txt 2>&1 && touch {out}/DONE; }}"


def backend_sets(w, lat="backend_s50_lat.npy"):
    return [f"backend_file={RES}/backends/{w}-lance/lance.npz", "backend_target=0.95", f"timing_compose={RES}/timing_v6/{w}-lance/{lat}"]


def timed():
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from aker_timed_jobs import lines_for
    out = []
    for w, b in cells():
        src = f"{RES}/pg_v9/{w}/{b}/timed/ogreedy.json"
        R = int(json.load(open(src))["args"]["R"])
        lj = json.load(open(f"{RES}/backends/{w}-lance/lance.json"))
        assert lj["deep"] >= R, (w, b, lj["deep"], R)
        o = f"{RES}/lance_v9/{w}/{b}/timed"
        out.append(wrap(cmd(src, backend_sets(w, f"backend_s50_lat_k{lj['deep']}.npy") + [f"out={o}"]), o))
        out += lines_for(src, w, float(b[1:]), f"{RES}/lance_aker/{w}/{b}", extra=backend_sets(w))
    Path("/tmp/mx/lance_timed.txt").write_text("\n".join(out) + "\n")
    print(f"{len(out)} lines -> /tmp/mx/lance_timed.txt")


def qv():
    names = []
    for w, b in cells():
        src = Path(f"{RES}/qvcache_det_pg/{w}/{b}")
        if not (src / "final.json").exists():
            continue
        dst = Path(f"{RES}/qvcache_det_lance/{w}/{b}")
        (dst / "runs").mkdir(parents=True, exist_ok=True)
        ans = Path(f"{RES}/backends/{w}-lance/lance_answer.npy")
        if not ans.exists():
            np.save(ans, np.load(f"{RES}/backends/{w}-lance/lance.npz")["answer_0.95"])
        cell = json.loads((src / "cell.json").read_text())
        cell["top"] = "/ann/" + str(ans)
        cell["backend"] = "lance"
        (dst / "cell.json").write_text(json.dumps(cell, indent=1))
        fin = json.loads((src / "final.json").read_text())
        (dst / "final.json").write_text(json.dumps(dict(fin, note="setting of the pgvector cell; recall against LanceDB's answers"),
                                                   indent=1))
        tag = fin["setting"]
        shutil.copy(src / "runs" / f"full_{tag}.json", dst / "runs" / f"full_{tag}.json")     # its args (qv_fetch_runs.py reads them)
        names.append(f"{w}:{b[1:]}")
    cpus = os.environ.get("LANCE_QV_CPUSET", "16-27")      # 12-02: 28-31 times the QVCache k = 100 cells again meanwhile
    env = (f"export QV_DIR={HOME}/third_party/qvcache-det QV_PCA_SAMPLE_RATE=10 QV_CPUSET={cpus}\n"
           f"QV_RES=qvcache_det_lance python3 simulations/approximate_hits/qv_det_final.py {' '.join(names)} --timed --workers 4\n"
           f"python3 simulations/approximate_hits/qv_fetch_runs.py --root qvcache_det_lance --cells {' '.join(names)} --workers 8\n")
    Path("/tmp/mx/lance_qv.sh").write_text("#!/bin/bash\ncd /local/home/jialind/ann-exact-caching\n" + env)
    print(f"{len(names)} QVCache cells -> /tmp/mx/lance_qv.sh")


def replay(cpus):
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from final_replay_jobs import qv_timed
    import final_replay_jobs as F
    F.QV_PREFIX = "timedf_"
    out = []
    for w, b in cells():
        R = json.load(open(f"{RES}/backends/{w}-lance/lance.json"))["deep"]
        arms = ["--arm none", f"--arm ours={RES}/lance_v9/{w}/{b}/timed/ogreedy.json"]
        for mode, name in (("aker", "aker"), ("prox", "proximity")):
            arms.append(f"--arm {name}={RES}/lance_aker/{w}/{b}/{mode}_timed/aker.json")
        q = qv_timed(w, float(b[1:]), root="qvcache_det_lance")
        if q:
            arms.append(f"--arm qvcache_official={q}")
        o = f"{RES}/throughput/replay_lance_{w}_{b}.json"
        out.append(f"[ ! -f {o} ] && taskset -c {cpus} env PYTHONPATH=. AWS_PROFILE=lance RUST_LOG=error {LANCE_PY} "
                   f"simulations/approximate_hits/throughput_replay.py --backend lance --workload {w} {' '.join(arms)} --clients 16 "
                   f"--backend-procs 8 --n 10000 --io-complete --k-deep {R} --pace-rereads --skip 70000 --cache-workers 8 --out {o} "
                   f"> /tmp/mx/replay_lance_{w}_{b}.log 2>&1")
    Path("/tmp/mx/replay_lance.txt").write_text("\n".join(out) + "\n")
    print(f"{len(out)} lines -> /tmp/mx/replay_lance.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["timed", "qv", "replay"])
    ap.add_argument("--cpus", default="32-47,80-95")
    a = ap.parse_args()
    {"timed": timed, "qv": qv, "replay": lambda: replay(a.cpus)}[a.group]()
