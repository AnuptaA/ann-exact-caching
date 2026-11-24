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
N_REPLAY = {"rc-diffusiondb": 20000, "rc-nq": 15000}       # requests per arm (the disk delivers ~15k reads/s: ~22 QPS at L 512)
INDEX_TP = {"rc-diffusiondb": "diskann_tp", "rc-nq": "index_tp"}   # links to the index, 10k node-cache sample queries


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


def replay_lines(only, sizes=None, tag=""):
    suffix = tag
    """One replay per workload over ALL its cache sizes: the backend processes (8, each generating a node-cache list from
    ~100k sample queries, one after another: ~1 h) load once, then every size's arms run; arms are named <arm>@<size> and
    split into replay_final_<w>_b<b>.json by --split (arms none / ours / aker / qvcache, as plot_throughput.py reads)."""
    out = []
    for w in only:
        wl = WORKLOADS[w]
        arms = ["--arm none"]
        for b in (sizes or wl.budgets):
            arms.append(f"--arm ours@{b:g}={RES}/final/{w}/b{b:g}/timed/ogreedy.json")
            for k, tag in picks(w, b).items():
                f = next((T / "runs" / w / f"{tag}_b{b:g}").glob("*.json"), None)
                arms.append(f"--arm {k}@{b:g}={f}")
        out.append(f"sh /tmp/mx/quiet_tp.sh env PYTHONPATH=. .venv-ann/bin/python {Path(__file__).parent}/throughput_replay.py "
                   f"--workload {w} {' '.join(arms)} --clients 16 --backend-procs 8 --n {N_REPLAY[w]} --io-complete --k-deep 128 "
                   f"--index-dir {RES}/backends/{w}/{INDEX_TP[w]} --out {T}/replay_multi_{w}.json > /tmp/mx/replay_multi_{w}.log 2>&1")
        out.append(f"python3 {Path(__file__).parent}/rc_throughput_jobs.py --split {w} --tag \"{suffix}\"")
    return out


def node_lines(only, sizes=None):
    """DiskANN with the cache's memory as node cache (equal memory), closed loop: the replay's none arm with --nodes N."""
    import json
    out = []
    for w in only:
        wl = WORKLOADS[w]
        nd = json.loads((RES / "timing_v6" / w / "backend_s50.json").read_text())["per_budget"]
        for b in (sizes or wl.budgets):
            n = nd.get(f"{b:g}", {}).get("nodes_cached")
            if not n:
                continue
            o = T / f"replay_final_{w}_node_b{b:g}.json"
            out.append(f"[ -f {o} ] || sh /tmp/mx/quiet_tp.sh env PYTHONPATH=. .venv-ann/bin/python {Path(__file__).parent}/throughput_replay.py "
                       f"--workload {w} --arm none --nodes {int(n)} --clients 16 --backend-procs 8 --n {N_REPLAY[w]} --io-complete "
                       f"--k-deep 128 --index-dir {RES}/backends/{w}/{INDEX_TP[w]} --out {o} > /tmp/mx/replay_node_{w}_b{b:g}.log 2>&1")
    return out


def split(w, tag=""):
    import json
    arms = json.loads((T / f"replay_multi_{w}{tag}.json").read_text())
    none = next(x for x in arms if x["arm"] == "none")
    for b in WORKLOADS[w].budgets:
        if not any(x["arm"].endswith(f"@{b:g}") for x in arms):
            continue
        sel = [none]
        for x in arms:
            if x["arm"].endswith(f"@{b:g}"):
                sel.append(dict(x, arm=x["arm"].split("@")[0]))
        (T / f"replay_final_{w}_b{b:g}.json").write_text(json.dumps(sel, indent=1))
        print('wrote replay_final_%s_b%g.json: %s' % (w, b, [x['arm'] for x in sel]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["rc-diffusiondb"])
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--split", default=None, help="split results/throughput/replay_multi_<w><tag>.json into per-size files")
    ap.add_argument("--tag", default="", help="suffix of the multi-size replay file")
    ap.add_argument("--sizes", type=float, nargs="*", default=None, help="only these cache sizes (replays)")
    ap.add_argument("--nodes", action="store_true", help="the equal-memory node-cache replays")
    a = ap.parse_args()
    if a.split:
        return split(a.split, a.tag)
    if a.nodes:
        print("\n".join(node_lines(a.only, a.sizes)))
        return
    print("\n".join(replay_lines(a.only, a.sizes, a.tag) if a.replay else recording_lines(a.only)))


if __name__ == "__main__":
    main()
