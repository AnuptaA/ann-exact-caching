#!/usr/bin/env python3
"""Open a DiskANN disk index with a node cache and report how many nodes it loaded.

DiskANN caches at most the distinct nodes visited by the sample searches, so a short sample can give fewer nodes than requested.
The count is read from the cache message DiskANN prints while loading (C-level stdout and stderr are captured). DiskANN 0.7
prints no count ("Loading the cache list into memory....done."), so then the count is inferred from the process memory the
cache takes: load with 0, N/2 and N nodes in fresh processes; if the memory grows in proportion to the request, all N loaded.

  python3 simulations/approximate_hits/node_cache_check.py --index-dir D --nodes N     prints one JSON line
Exit status 1 when the count cannot be read from the output (the cache lines are printed to stderr)."""
import argparse
import json
import os
import re
import sys
import tempfile

PATTERNS = (
    r"(?:cach\w*)\D{0,60}?(\d[\d,]*)\s+nodes",
    r"(\d[\d,]*)\s+nodes\D{0,60}?cach",
    r"cache[ _]list\D{0,40}?(\d[\d,]*)",
    r"cach\w*\s+(?:size|count)\D{0,10}?(\d[\d,]*)",
)


def cache_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if "cach" in line.lower()]


def parse_loaded(text: str) -> int | None:
    """The node count in the last cache line that states one, else None."""
    found = None
    for line in cache_lines(text):
        for pattern in PATTERNS:
            m = re.search(pattern, line, flags=re.IGNORECASE)
            if m:
                found = int(m.group(1).replace(",", ""))
                break
    return found


def open_captured(index_dir: str, nodes: int, threads: int) -> str:
    from simulations.approximate_hits.diskann_aio import open_disk_index
    sys.stdout.flush()
    sys.stderr.flush()
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        saved = os.dup(1), os.dup(2)
        os.dup2(tmp.fileno(), 1)
        os.dup2(tmp.fileno(), 2)
        try:
            open_disk_index(max_wait=3600, index_directory=index_dir, num_threads=threads, num_nodes_to_cache=nodes,
                            cache_mechanism=1 if nodes else 0, index_prefix="ann")
        finally:
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])
        tmp.seek(0)
        return tmp.read().decode(errors="replace")


def rss_kb() -> int:
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("VmRSS:"))


def rss_child(index_dir: str, nodes: int, threads: int) -> int:
    """Child process: memory the index takes with `nodes` cached, in kB, printed as JSON."""
    before = rss_kb()
    open_captured(index_dir, nodes, threads)
    print(json.dumps({"delta_kb": rss_kb() - before}))
    return 0


def measure_kb(index_dir: str, nodes: int, threads: int) -> int:
    import subprocess
    cmd = [sys.executable, __file__, "--index-dir", index_dir, "--nodes", str(nodes), "--threads", str(threads), "--rss-child"]
    res = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH="."))
    if res.returncode:
        raise SystemExit(f"memory probe failed at {nodes} nodes:\n{res.stderr}")
    return json.loads(res.stdout.strip().splitlines()[-1])["delta_kb"]


def loaded_from_deltas(nodes: int, d0: int, d_half: int, d_full: int, tolerance: float = 0.02) -> int:
    """Nodes loaded, from the memory taken with 0, nodes // 2 and nodes requested. If the cache memory (above the empty-cache
    load) grows in proportion to the request, the full request loaded; else the count is estimated from the half request."""
    half, full = d_half - d0, d_full - d0
    if half <= 0:
        return 0
    if full >= (1 - tolerance) * half * nodes / (nodes // 2):
        return nodes
    return min(nodes - 1, int((nodes // 2) * full / half))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", required=True)
    ap.add_argument("--nodes", type=int, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rss-child", action="store_true")
    a = ap.parse_args()
    if a.nodes == 0:
        print(json.dumps({"requested": 0, "loaded": 0}))
        return 0
    if a.rss_child:
        return rss_child(a.index_dir, a.nodes, a.threads)
    text = open_captured(a.index_dir, a.nodes, a.threads)
    loaded = parse_loaded(text)
    if loaded is not None:
        print(json.dumps({"requested": a.nodes, "loaded": loaded, "method": "message"}))
        return 0
    d0, d_half, d_full = (measure_kb(a.index_dir, n, a.threads) for n in (0, a.nodes // 2, a.nodes))
    loaded = loaded_from_deltas(a.nodes, d0, d_half, d_full)
    print(json.dumps({"requested": a.nodes, "loaded": loaded, "method": "memory", "delta_kb": [d0, d_half, d_full]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
