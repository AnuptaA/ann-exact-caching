#!/usr/bin/env python3
"""Open a DiskANN disk index with a node cache and report how many nodes it loaded.

DiskANN caches at most the distinct nodes visited by the sample searches, so a short sample can give fewer nodes than requested.
The count is read from the cache message DiskANN prints while loading (C-level stdout and stderr are captured).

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", required=True)
    ap.add_argument("--nodes", type=int, required=True)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.nodes == 0:
        print(json.dumps({"requested": 0, "loaded": 0}))
        return 0
    text = open_captured(a.index_dir, a.nodes, a.threads)
    loaded = parse_loaded(text)
    if loaded is None:
        print("cache count not found in the DiskANN output; cache lines:", file=sys.stderr)
        print("\n".join(cache_lines(text)) or "(none)", file=sys.stderr)
        return 1
    print(json.dumps({"requested": a.nodes, "loaded": loaded}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
