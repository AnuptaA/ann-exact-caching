#!/usr/bin/env python3
"""Throughput recordings of the candidate workloads (doc 9av): for every cache size, the Aker and QVCache settings the
timing plot picked (best hit rate meeting the target in the timed run), re-run with every request timed
(--timing-every 1, as the replay needs per-request decisions) into results/throughput/runs/<workload>/<tag>_b<b>.
Ours (final config) is replayed from results/final/<workload>/b<b>/timed/ogreedy.json. CPU only.

  python3 simulations/approximate_hits/rc_throughput_jobs.py [--only rc-diffusiondb] > /tmp/mx/rc_tp_rec.txt
  python3 simulations/approximate_hits/rc_throughput_jobs.py --replay [--only ...]    # the replay commands (sequential)
"""
import re
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from simulations.approximate_hits import jobs_v6, plot_timing as pt          # noqa: E402
from simulations.approximate_hits.workloads import WORKLOADS, RES            # noqa: E402
from simulations.approximate_hits.rc_timing_jobs import MAXQ                  # noqa: E402

T = RES / "throughput"


def picks(name, b):
    r = pt.load_v6(name, b)
    out = {}
    for k in ("aker", "qvcache"):
        if k in r:
            out[k] = r[k]["file"][: -len(f"_b{b:g}")]
    return out


def recording_lines(only):
    src = {}
    for l in jobs_v6.timing_lines():
        m = re.search(r"/timing_v6/(rc-[a-z]+)/([^ ]+)_b([0-9.e-]+)/DONE", l)
        if m:
            src[(m.group(1), m.group(2), m.group(3))] = l
    out = []
    for w in only:
        for b in WORKLOADS[w].budgets:
            for k, tag in picks(w, b).items():
                l = src.get((w, tag, f"{b:g}"))
                if l is None:
                    continue
                d = T / "runs" / w
                l = l.replace(f"/timing_v6/{w}/", f"/throughput/runs/{w}/").replace("--timing-every 50", "--timing-every 1")
                l = l.replace(f"timing_v6/{w}", f"throughput/runs/{w}")
                if w in MAXQ:          # NQ: backend answers cover the first 50,000 requests (answers_chunked.py phase A)
                    l = l.replace(" --out ", f" --max-queries {MAXQ[w]} --out ", 1)
                out.append(f"mkdir -p {d}/logs && " + l)
    return out


def replay_lines(only):
    out = []
    for w in only:
        wl = WORKLOADS[w]
        nodes = wl.node_cache()
        for b in wl.budgets:
            p = picks(w, b)
            arms = ["--arm none", f"--arm ours={RES}/final/{w}/b{b:g}/timed/ogreedy.json"]
            for k, tag in p.items():
                f = next((T / "runs" / w / f"{tag}_b{b:g}").glob("*.json"), None)
                arms.append(f"--arm {k}={f}")
            out.append(f"sh /tmp/mx/quiet_tp.sh env PYTHONPATH=. .venv-ann/bin/python {Path(__file__).parent}/throughput_replay.py "
                       f"--workload {w} {' '.join(arms)} --clients 16 --backend-procs 8 --n 1000000 --io-complete --k-deep 128 "
                       f"--out {T}/replay_final_{w}_b{b:g}.json > /tmp/mx/replay_final_{w}_b{b:g}.log 2>&1")
        # DiskANN with the cache's memory as node cache: the base node cache and the equal-memory one (throughput_backend.py)
        import json
        nd = json.loads((RES / "timing_v6" / w / "backend_s50.json").read_text())["per_budget"]
        for b in wl.budgets:
            n = nd.get(f"{b:g}", {}).get("nodes_cached")
            for nodes, tag in ((None, "base"), (n, "equal")):
                if tag == "equal" and not n:
                    continue
                o = T / f"nodes_{w}_b{b:g}_{tag}.json"
                out.append(f"[ -f {o} ] || sh /tmp/mx/quiet_tp.sh env PYTHONPATH=. .venv-ann/bin/python "
                           f"{Path(__file__).parent}/throughput_backend.py --workload {w} --threads 16 --n 3000 --out {o}"
                           + (f" --nodes {int(nodes)}" if nodes else "") + f" > /tmp/mx/nodes_{w}_b{b:g}_{tag}.log 2>&1")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["rc-diffusiondb", "rc-nq"])
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    print("\n".join(replay_lines(a.only) if a.replay else recording_lines(a.only)))


if __name__ == "__main__":
    main()
