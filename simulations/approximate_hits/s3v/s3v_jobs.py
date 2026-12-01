#!/usr/bin/env python3
"""Amazon S3 Vectors as the backend (12-01): job lines for the timed runs, the QVCache cells and the replays, on the 20 cells of the
pgvector set (pg_v8). Each run is the pgvector-backed run of the cell with only the backend changed: labels against S3 Vectors'
answers (s3v_query.py answers: backends/<w>-s3v/s3v.npz, target "s3"), every miss charged S3 Vectors' measured single-client
latency (timing_v6/<w>-s3v; ours' misses the latency of its deep-list query, topK --k-deep). Our own 4-bit shell codes as with
pgvector (S3 Vectors exposes no compressed codes); v9 (automatic ef2); balls at most --k-deep vectors (one QueryVectors response holds
at most 100 results; a deeper list needs more round trips).

  timed   ours -> results/s3v_v9/<w>/<b>/timed; Aker, Proximity+ (their tuned settings, as in pg_aker) -> results/s3v_aker/<w>/<b>/...
          -> /tmp/mx/s3v_timed.txt
  qv      QVCache cells results/qvcache_det_s3/<w>/b<b> (the pgvector cell with top = S3 Vectors' answers, same setting) and
          /tmp/mx/s3v_qv.sh (timed run + fetch counts)
  replay  one replay per cell against the live index: none, ours, aker, proximity, qvcache_official; 16 clients, 8 backend processes
          (as for DiskANN and pgvector; the no-cache arm then stays under the index's throttling rate), 8 cache workers, the last
          10,000 queries of each stream
          -> /tmp/mx/replay_s3v.txt (results/throughput/replay_s3v_<w>_b<b>.json)

  python3 simulations/approximate_hits/s3v/s3v_jobs.py timed|qv|replay --k-deep 100
"""
import sys
import json
import glob
import shutil
import argparse
import subprocess
from pathlib import Path

import numpy as np

RES = "simulations/approximate_hits/results"
AUTO = ["core_ef2=2048", "core_ef2_auto=0.99", "core_ef2_auto_every=10", "core_ef2_auto_n=200"]
HOME = str(Path.home())


def cells():
    return sorted((f.split("/")[-4], f.split("/")[-3]) for f in glob.glob(f"{RES}/pg_v8/*/b*/timed/ogreedy.json"))


def cmd(src, sets):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in sets], [])
    return subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()


def wrap(c, out):
    return f"mkdir -p {out} && [ -f {out}/DONE ] || {{ {c} > {out}/log.txt 2>&1 && touch {out}/DONE; }}"


def backend_sets(w, lat="backend_s50_lat.npy"):
    return [f"backend_file={RES}/backends/{w}-s3v/s3v.npz", "backend_target=s3", f"timing_compose={RES}/timing_v6/{w}-s3v/{lat}"]


def timed(kd):
    out = []
    for w, b in cells():
        src = f"{RES}/pg_v8/{w}/{b}/timed/ogreedy.json"
        a = json.load(open(src))["args"]
        o = f"{RES}/s3v_v9/{w}/{b}/timed"
        sets = AUTO + backend_sets(w, f"backend_s50_lat_k{kd}.npy") + [f"R={min(int(a['R']), kd)}",
                                                                       f"max_ball_k={min(int(a['max_ball_k']), kd)}", f"out={o}"]
        out.append(wrap(cmd(src, sets), o))
        # Aker / Proximity+ at their tuned settings (aker_timed_jobs.lines_for: the library environment and setting of each mode)
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from aker_timed_jobs import lines_for
        out += lines_for(src, w, float(b[1:]), f"{RES}/s3v_aker/{w}/{b}", extra=backend_sets(w))
    Path("/tmp/mx/s3v_timed.txt").write_text("\n".join(out) + "\n")
    print(f"{len(out)} lines -> /tmp/mx/s3v_timed.txt")


def qv():
    names = []
    for w, b in cells():
        src = Path(f"{RES}/qvcache_det_pg/{w}/{b}")
        if not (src / "final.json").exists():
            continue
        dst = Path(f"{RES}/qvcache_det_s3/{w}/{b}")
        (dst / "runs").mkdir(parents=True, exist_ok=True)
        ans = Path(f"{RES}/backends/{w}-s3v/s3v_answer.npy")
        if not ans.exists():
            np.save(ans, np.load(f"{RES}/backends/{w}-s3v/s3v.npz")["answer_s3"])
        cell = json.loads((src / "cell.json").read_text())
        cell["top"] = "/ann/" + str(ans)
        cell["backend"] = "s3v"
        (dst / "cell.json").write_text(json.dumps(cell, indent=1))
        fin = json.loads((src / "final.json").read_text())
        (dst / "final.json").write_text(json.dumps(dict(fin, note="setting of the pgvector cell; recall against S3 Vectors' answers"),
                                                   indent=1))
        tag = fin["setting"]
        shutil.copy(src / "runs" / f"full_{tag}.json", dst / "runs" / f"full_{tag}.json")     # its args (qv_fetch_runs.py reads them)
        # (no links to the pgvector cell's base sample: qv_real.py writes its own in the cell, and a link would dangle in the container)
        names.append(f"{w}:{b[1:]}")
    env = (f"export QV_DIR={HOME}/third_party/qvcache-det QV_PCA_SAMPLE_RATE=10 QV_CPUSET=16-31\n"
           f"QV_RES=qvcache_det_s3 python3 simulations/approximate_hits/qv_det_final.py {' '.join(names)} --timed --workers 4\n"
           f"python3 simulations/approximate_hits/qv_fetch_runs.py --root qvcache_det_s3 --cells {' '.join(names)} --workers 8\n")
    Path("/tmp/mx/s3v_qv.sh").write_text("#!/bin/bash\ncd /local/home/jialind/ann-exact-caching\n" + env)
    print(f"{len(names)} QVCache cells -> /tmp/mx/s3v_qv.sh")


def replay(kd):
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from final_replay_jobs import qv_timed
    import final_replay_jobs as F
    F.QV_PREFIX = "timedf_"
    out = []
    for w, b in cells():
        arms = ["--arm none", f"--arm ours={RES}/s3v_v9/{w}/{b}/timed/ogreedy.json"]
        for mode, name in (("aker", "aker"), ("prox", "proximity")):
            arms.append(f"--arm {name}={RES}/s3v_aker/{w}/{b}/{mode}_timed/aker.json")
        q = qv_timed(w, float(b[1:]), root="qvcache_det_s3")
        if q:
            arms.append(f"--arm qvcache_official={q}")
        o = f"{RES}/throughput/replay_s3v_{w}_{b}.json"
        out.append(f"[ ! -f {o} ] && taskset -c 44-47,92-95 env PYTHONPATH=. AWS_PROFILE=s3v .venv/bin/python "
                   f"simulations/approximate_hits/throughput_replay.py --backend s3v --workload {w} {' '.join(arms)} --clients 16 "
                   f"--backend-procs 8 --n 10000 --io-complete --k-deep {kd} --pace-rereads --skip 70000 --cache-workers 8 --out {o} "
                   f"> /tmp/mx/replay_s3v_{w}_{b}.log 2>&1")
    Path("/tmp/mx/replay_s3v.txt").write_text("\n".join(out) + "\n")
    print(f"{len(out)} lines -> /tmp/mx/replay_s3v.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["timed", "qv", "replay"])
    ap.add_argument("--k-deep", type=int, default=100)
    a = ap.parse_args()
    {"timed": lambda: timed(a.k_deep), "qv": qv, "replay": lambda: replay(a.k_deep)}[a.group]()
