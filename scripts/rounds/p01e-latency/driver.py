"""Helpers for the p01e-latency steps: node counts of the equal-memory node cache, DiskANN-alone points, replays.

  driver.py nodes --cell C --budget B [--phi P]          print the node count (base cache + (1 - phi) * M / node bytes)
  driver.py check --cell C --budget-list B.. [--phi-budget B --phi-list P..] --out F   nodes_check.json (see below)
  driver.py point --cell C --budget B [--phi P] --out D  alone (1 client) and 1/16-client throughput at that node count
  driver.py replay --cell C --out F [--budget B --phi P] [--arm name=path ...] [--node-budget B ...]
      closed-loop replay (16 clients, 8 DiskANN processes); each --node-budget adds a node@B arm (phi = 0) to the same invocation

check opens the index at every node count the cell uses (the sample raised until the largest count loads in full) and exits
nonzero when DiskANN loads fewer nodes than charged; point and replay (--check F) refuse a count the check did not find loaded.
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
SAMPLE = int(os.environ.get("RECAL_F01_SAMPLE", 5000))      # first node-cache sample size tried; 0 = the index's own sample
SAMPLE_STEPS = (1, 4, 16)                                   # multiples of SAMPLE tried until every charged node is loaded
CLIENTS = 16
PROCS = 8
N_REPLAY = int(os.environ.get("RECAL_F01_REPLAY_N", 2000 if DRY else 1000000))
SAMPLE_EVERY = 500 if DRY else 50
K_DEEP = 100
INDEX = {"spacev": "backends/spacev10m/diskann", "triviaqa": "backends/index_study/aker_tqa/index",
         "rc-diffusiondb": "backends/rc-diffusiondb/diskann", "medrag-ip-100k": "backends/medrag-ip/diskann"}


def family(cell):
    return "spacev" if cell.startswith("spacev") else "triviaqa" if cell.startswith("triviaqa") else cell


def link_dir(cell, sample):
    """The index folder with the first `sample` sample points (a links folder, made on first use); 0: the index's own folder."""
    base = RES / INDEX[family(cell)]
    if not sample:
        return base
    link = base.with_name(f"{base.name}_tp{sample // 1000}k")
    if not (link / "ann_sample_data.bin").exists():
        subprocess.run([sys.executable, "simulations/approximate_hits/make_tp_index_dirs.py", "--n", str(sample), str(base)], check=True)
    return link


def verified(check_path, nodes):
    """(index folder, sample, loaded) for a node count the check step found fully loaded; exits otherwise (RECAL_F01_ALLOW_SHORT=1 accepts a short load)."""
    path = Path(check_path)
    if not path.exists():
        sys.exit(f"node cache check missing: {path} (the nodes_check step must run first)")
    rec = json.loads(path.read_text())
    got = next((c["loaded"] for c in rec["checks"] if c["requested"] == nodes), None)
    if got != nodes:
        if os.environ.get("RECAL_F01_ALLOW_SHORT") != "1" or got is None:
            sys.exit(f"node cache: {nodes} nodes charged, {got} loaded (check {path})")
        print(f"SHORT LIST: {nodes} nodes charged, {got} loaded (check {path})", flush=True)
    return link_dir(rec["cell"], rec["sample"]), rec["sample"], got


def memory(cell, budget):
    """(M in bytes at this budget, node bytes, base node cache) of the cell."""
    from simulations.approximate_hits.prep_io import load_prep
    from simulations.approximate_hits.workloads import get
    w = get(cell)
    db = load_prep(RES / "online" / w.prep, native=True)[0]
    n, dim = db.shape
    item = db.dtype.itemsize
    degree = max_degree_of(RES / INDEX[family(cell)], dim, item)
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


def probe(index, nodes):
    """Record (loaded, estimated_loaded, method, points_kb) of opening `index` asking for `nodes`, from a fresh process."""
    cmd = [sys.executable, "simulations/approximate_hits/node_cache_check.py", "--index-dir", str(index), "--nodes", str(nodes)]
    res = subprocess.run(cmd, check=False, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH="."))
    if res.returncode:
        sys.exit(f"node cache probe failed for {index} nodes {nodes}:\n{res.stderr}")
    return json.loads(res.stdout.strip().splitlines()[-1])


def check(a):
    """Raise the sample until the largest node count of the cell loads in full, then probe every count the cell uses.

    Writes nodes_check.json (sample, requested and loaded per count, and the measurement of the largest count: estimated count,
    method and memory points; the smaller counts are inferred from it); exits when a count still loads short."""
    counts = {node_count(a.cell, None, None)}
    counts |= {node_count(a.cell, b, 0.0) for b in a.budget_list}
    counts |= {node_count(a.cell, a.phi_budget, p) for p in a.phi_list}
    counts = sorted(counts)
    samples = [SAMPLE * m for m in SAMPLE_STEPS] + [0] if SAMPLE else [0]
    if os.environ.get("RECAL_F01_NO_FALLBACK") == "1":
        samples = [SAMPLE]              # one list only: fail when it does not load every node
    for sample in samples:
        index = link_dir(a.cell, sample)
        measured = probe(index, counts[-1])
        top = measured["loaded"]
        print(f"sample {sample or 'own'}: requested {counts[-1]}, loaded {top} (estimate {measured.get('estimated_loaded')})", flush=True)
        if top >= counts[-1]:
            break
    # a cache list is the most visited nodes of the sample, so when the largest count loads in full every smaller one does too
    checks = [{"requested": n, "loaded": n if top >= counts[-1] else probe(index, n)["loaded"],
               "measured": n == counts[-1], "inferred": n != counts[-1] and top >= counts[-1]} for n in counts]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"cell": a.cell, "sample": sample, "measurement": measured, "checks": checks}, indent=1))
    short = [c for c in checks if c["loaded"] != c["requested"]]
    if short:
        sys.exit(f"node cache loads fewer nodes than charged at sample {sample or 'own'}: {short}")


def point(a):
    nodes = node_count(a.cell, a.budget, a.phi)
    idx, sample, loaded = verified(a.check, nodes)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = str(idx)
    prep = str(RES / "online" / a.cell)
    py = sys.executable
    block = common.block_spec("diskann" if a.phi is None else "node")
    run(["taskset", "-c", block, py, "scripts/prep/alone.py", "--prep", prep, "--stream", "trace", "--nodes", str(nodes), "--index-dir", idx,
         "--sample-every", str(SAMPLE_EVERY), "--k-deep", str(K_DEEP), "--out", str(out / "backend_s50.json")])
    run([py, "simulations/approximate_hits/throughput_backend.py", "--workload", a.cell, "--nodes", str(nodes), "--index-dir", idx,
         "--threads", "1", str(CLIENTS), "--n", "400" if DRY else "4000", "--out", str(out / "throughput.json")])
    (out / "nodes.json").write_text(json.dumps({"cell": a.cell, "budget": a.budget, "phi": a.phi, "nodes": nodes,
                                         "requested": nodes, "loaded": loaded, "sample": sample}))


def latency(a):
    """Normal and deep DiskANN latency of the cell at its base node cache, measured on this machine into a.out (timing_v6/<cell>)."""
    import socket

    nodes = node_count(a.cell, None, None)
    idx, sample, loaded = verified(a.check, nodes)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run(["taskset", "-c", common.block_spec("diskann"), sys.executable, "scripts/prep/alone.py", "--prep", str(RES / "online" / a.cell),
         "--stream", "trace", "--nodes", str(nodes), "--index-dir", str(idx), "--sample-every", str(SAMPLE_EVERY),
         "--k-deep", str(K_DEEP), "--out", str(out / "backend_s50.json")])
    (out / common.LATENCY_PROVENANCE).write_text(json.dumps({"host": socket.gethostname(), "cell": a.cell, "nodes": nodes,
                                                             "loaded": loaded, "sample": sample}))


def replay(a):
    nodes = node_count(a.cell, a.budget, a.phi)
    idx, _, _ = verified(a.check, nodes)
    cmd = [sys.executable, "simulations/approximate_hits/throughput_replay.py", "--workload", a.cell]
    warm = None
    for arm in a.arm:
        cmd += ["--arm", arm]
        if "=" in arm and warm is None:
            warm = json.loads(Path(arm.split("=", 1)[1]).read_text())["args"]["warmup"]
    if warm is not None:
        cmd += ["--warm", str(warm)]       # the recorded runs' warm-up (a dry run's shorter stream gives a smaller one)
    for b in a.node_budget:
        count = node_count(a.cell, b, 0.0)
        verified(a.check, count)
        cmd += ["--node-arm", f"node@{b:g}={count}"]
    cmd += ["--nodes", str(nodes), "--clients", str(CLIENTS), "--backend-procs", str(PROCS), "--n", str(a.n or N_REPLAY),
            "--io-complete", "--k-deep", str(a.k_deep or K_DEEP), "--index-dir", str(idx), "--out", a.out]
    if a.skip:
        cmd += ["--skip", str(a.skip)]
    if a.cache_workers:
        cmd += ["--cache-workers", str(a.cache_workers)]
    run(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["nodes", "check", "point", "latency", "replay"])
    ap.add_argument("--cell", required=True)
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--phi", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--node-budget", type=float, action="append", default=[])
    ap.add_argument("--check", default=None, help="nodes_check.json of the cell (point, replay)")
    ap.add_argument("--n", type=int, default=None, help="replay: requests replayed (default N_REPLAY)")
    ap.add_argument("--skip", type=int, default=0, help="replay: recorded requests skipped after the warm-up")
    ap.add_argument("--cache-workers", type=int, default=0, help="replay: cache processes (0: the one cache thread)")
    ap.add_argument("--k-deep", type=int, default=0, help="replay: the deep list R a miss fetches (default K_DEEP)")
    ap.add_argument("--budget-list", type=float, nargs="*", default=[], help="check: every budget of the cell")
    ap.add_argument("--phi-budget", type=float, default=None, help="check: the budget of the phi sweep")
    ap.add_argument("--phi-list", type=float, nargs="*", default=[], help="check: the phi sweep's phi values")
    a = ap.parse_args()
    if a.what == "nodes":
        print(node_count(a.cell, a.budget, a.phi))
    elif a.what == "check":
        check(a)
    elif a.what == "point":
        point(a)
    elif a.what == "latency":
        latency(a)
    else:
        replay(a)


if __name__ == "__main__":
    main()
