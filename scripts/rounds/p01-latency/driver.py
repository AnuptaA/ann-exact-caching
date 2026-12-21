"""Helpers for the p01-latency steps: node counts of the equal-memory node cache, DiskANN-alone points, replays.

  driver.py nodes --cell C --budget B [--phi P]          print the node count (base cache + (1 - phi) * M / node bytes)
  driver.py point --cell C --budget B [--phi P] --out D  alone (1 client) and 1/16-client throughput at that node count
  driver.py replay --cell C --out F [--budget B --phi P] [--arm name=path ...]   closed-loop replay (16 clients, 8 DiskANN processes)

--phi omitted: the base node cache only. Dry run (RECAL_DRY=1): fewer timed queries and replayed requests.
Run from the repository root with PYTHONPATH=. (the round runner does)."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from simulations.approximate_hits.node_bytes import max_degree_of, node_bytes  # noqa: E402

RES = Path(os.environ.get("RECAL_RES", "simulations/approximate_hits/results"))
DRY = os.environ.get("RECAL_DRY") == "1"
SAMPLE = int(os.environ.get("RECAL_F01_SAMPLE", 5000))      # DiskANN node-cache sample queries; 0 = the index's own sample
CLIENTS = 16
PROCS = 8
N_REPLAY = int(os.environ.get("RECAL_F01_REPLAY_N", 2000 if DRY else 1000000))
SAMPLE_EVERY = 500 if DRY else 50
K_DEEP = 100
INDEX = {"spacev": "backends/spacev10m/diskann", "triviaqa": "backends/index_study/aker_tqa/index",
         "rc-diffusiondb": "backends/rc-diffusiondb/diskann", "medrag-ip-100k": "backends/medrag-ip/diskann"}


def family(cell):
    return "spacev" if cell.startswith("spacev") else "triviaqa" if cell.startswith("triviaqa") else cell


def index_dir(cell):
    """The index folder every arm of the round opens: the _tp5k links folder (a smaller node-cache sample), made on first use."""
    base = RES / INDEX[family(cell)]
    if not SAMPLE:
        return base
    link = base.with_name(f"{base.name}_tp{SAMPLE // 1000}k")
    if not (link / "ann_sample_data.bin").exists():
        subprocess.run([sys.executable, "simulations/approximate_hits/make_tp_index_dirs.py", "--n", str(SAMPLE), str(base)], check=True)
    return link


def memory(cell, budget):
    """(M in bytes at this budget, node bytes, base node cache) of the cell."""
    from simulations.approximate_hits.prep_io import load_prep
    from simulations.approximate_hits.workloads import get
    w = get(cell)
    db = load_prep(RES / "online" / w.prep, native=True)[0]
    n, dim = db.shape
    item = db.dtype.itemsize
    degree = max_degree_of(index_dir(cell), dim, item)
    return budget * n * dim * item, node_bytes(dim, item, degree), w.node_cache()


def node_count(cell, budget, phi):
    """Base node cache plus the node cache's share (1 - phi) of the budget's memory (phi None: the base cache only)."""
    if phi is None:
        from simulations.approximate_hits.workloads import get
        return get(cell).node_cache()
    mem, node_bytes, base = memory(cell, budget)
    return base + int(round((1.0 - phi) * mem / node_bytes))


def run(cmd):
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=dict(os.environ, PYTHONPATH="."))


def point(a):
    nodes = node_count(a.cell, a.budget, a.phi)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = str(index_dir(a.cell))
    prep = str(RES / "online" / a.cell)
    py = sys.executable
    block = common.block_spec("diskann" if a.phi is None else "node")
    run(["taskset", "-c", block, py, "scripts/prep/alone.py", "--prep", prep, "--stream", "trace", "--nodes", str(nodes), "--index-dir", idx,
         "--sample-every", str(SAMPLE_EVERY), "--out", str(out / "backend_s50.json")])
    run([py, "simulations/approximate_hits/throughput_backend.py", "--workload", a.cell, "--nodes", str(nodes), "--index-dir", idx,
         "--threads", "1", str(CLIENTS), "--n", "400" if DRY else "4000", "--out", str(out / "throughput.json")])
    (out / "nodes.json").write_text(json.dumps({"cell": a.cell, "budget": a.budget, "phi": a.phi, "nodes": nodes}))


def replay(a):
    nodes = node_count(a.cell, a.budget, a.phi)
    cmd = [sys.executable, "simulations/approximate_hits/throughput_replay.py", "--workload", a.cell]
    warm = None
    for arm in a.arm:
        cmd += ["--arm", arm]
        if "=" in arm and warm is None:
            warm = json.loads(Path(arm.split("=", 1)[1]).read_text())["args"]["warmup"]
    if warm is not None:
        cmd += ["--warm", str(warm)]       # the recorded runs' warm-up (a dry run's shorter stream gives a smaller one)
    cmd += ["--nodes", str(nodes), "--clients", str(CLIENTS), "--backend-procs", str(PROCS), "--n", str(N_REPLAY), "--io-complete",
            "--k-deep", str(K_DEEP), "--index-dir", str(index_dir(a.cell)), "--out", a.out]
    run(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["nodes", "point", "replay"])
    ap.add_argument("--cell", required=True)
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--phi", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--arm", action="append", default=[])
    a = ap.parse_args()
    if a.what == "nodes":
        print(node_count(a.cell, a.budget, a.phi))
    elif a.what == "point":
        point(a)
    else:
        replay(a)


if __name__ == "__main__":
    main()
