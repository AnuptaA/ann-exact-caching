#!/usr/bin/env python3
"""Open a DiskANN disk index with a node cache and report how many nodes it loaded.

DiskANN caches at most the distinct nodes visited by the sample searches, so a short sample can give fewer nodes than requested.
The count is read from the cache message DiskANN prints while loading (C-level stdout and stderr are captured). DiskANN 0.7
prints no count ("Loading the cache list into memory....done."), so then the count is inferred from the process memory the
cache takes: load with N/8, N/4, N/2 and N nodes in fresh processes and read the count off the memory slope.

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


def open_captured(index_dir: str, nodes: int, threads: int):
    """(captured output, index). The caller keeps the index while it measures memory: freeing it releases the cache."""
    from simulations.approximate_hits.diskann_aio import open_disk_index
    sys.stdout.flush()
    sys.stderr.flush()
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        saved = os.dup(1), os.dup(2)
        os.dup2(tmp.fileno(), 1)
        os.dup2(tmp.fileno(), 2)
        try:
            index = open_disk_index(max_wait=3600, index_directory=index_dir, num_threads=threads, num_nodes_to_cache=nodes,
                            cache_mechanism=1 if nodes else 0, index_prefix="ann")
        finally:
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])
        tmp.seek(0)
        return tmp.read().decode(errors="replace"), index


MIN_KB_PER_NODE = 0.2     # a cached node holds at least its vector and its neighbor list
TOLERANCE = 0.01          # measurement noise of the memory method; a larger shortfall is reported as loaded


def rss_kb() -> int:
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("VmRSS:"))


def rss_child(index_dir: str, nodes: int, threads: int) -> int:
    """Child process: memory the index takes with `nodes` cached, in kB, printed as JSON."""
    before = rss_kb()
    _, index = open_captured(index_dir, nodes, threads)
    delta = rss_kb() - before
    print(json.dumps({"delta_kb": delta}))
    del index
    return 0


def measure_kb(index_dir: str, nodes: int, threads: int) -> int:
    import subprocess
    cmd = [sys.executable, __file__, "--index-dir", index_dir, "--nodes", str(nodes), "--threads", str(threads), "--rss-child"]
    res = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH="."))
    if res.returncode:
        raise SystemExit(f"memory probe failed at {nodes} nodes:\n{res.stderr}")
    return json.loads(res.stdout.strip().splitlines()[-1])["delta_kb"]


def loaded_from_deltas(nodes: int, points: list[tuple[int, int]], tolerance: float = TOLERANCE) -> tuple[int, float]:
    """Nodes loaded when `nodes` were requested, from (requested, memory kB) points of fresh processes at nodes // 8, // 4, // 2
    and nodes. The memory has a constant part (sample searches, visit counters) and a part per cached node. The slope comes
    from the two smallest points, which load in full; the count at `nodes` is then read off the memory above the second point.
    Returns (loaded, estimate): loaded is `nodes` when the estimate is within the tolerance, else the estimate."""
    (n1, d1), (n2, d2) = points[0], points[1]
    slope = (d2 - d1) / (n2 - n1)
    if slope < MIN_KB_PER_NODE:
        raise SystemExit(f"memory grows by {slope:.3f} kB per node, below one node's size: {points}")
    loaded = n2 + (points[-1][1] - d2) / slope
    if loaded >= (1 - tolerance) * nodes:
        return nodes, loaded
    return max(0, int(loaded)), loaded


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", required=True)
    ap.add_argument("--nodes", type=int, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rss-child", action="store_true")
    a = ap.parse_args()
    if a.rss_child:
        return rss_child(a.index_dir, a.nodes, a.threads)
    if a.nodes == 0:
        print(json.dumps({"requested": 0, "loaded": 0}))
        return 0
    text, _ = open_captured(a.index_dir, a.nodes, a.threads)
    loaded = parse_loaded(text)
    if loaded is not None:
        print(json.dumps({"requested": a.nodes, "loaded": loaded, "method": "message"}))
        return 0
    points = [(n, measure_kb(a.index_dir, n, a.threads)) for n in (a.nodes // 8, a.nodes // 4, a.nodes // 2, a.nodes)]
    loaded, estimate = loaded_from_deltas(a.nodes, points)
    print(json.dumps({"requested": a.nodes, "loaded": loaded, "estimated_loaded": round(estimate), "method": "memory",
                      "points_kb": points}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
