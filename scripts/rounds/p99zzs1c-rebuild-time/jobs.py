"""p99zzs1c-rebuild-time: time of one sequential HNSW build (one thread, M = 32) at the cache sizes of SPACEV Zipf 0.99 at 100M,
10% (the compaction rebuild of the cache graph runs sequentially under core_seq_build). Sizes: the cell's final entry count of
p51 (32,640) and cached vector count (560,186), and 100,000; ef_construction 40 and 200. Untimed measurement, writes
rebuild_time.json under the round's folder."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p99zzs1c-rebuild-time"
CELL = "spacev-aker-0.99"
SIZES = (32640, 100000, 560186)
EF = (40, 200)


def cells(dataset):
    return [(CELL, 0.1)] if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    out = common.RUNS / RUN / dataset / "rebuild_time" / "rebuild_time.json"
    sizes = SIZES[:1] if common.DRY else SIZES
    cmd = (f"PYTHONPATH=. {common.PY} scripts/rounds/rebuild_time.py --workload {cell} --out {out} "
           f"--sizes {' '.join(str(n) for n in sizes)} --ef {' '.join(str(e) for e in EF)}")
    return [("rebuild_time", cmd, str(out), [])]


def expected(dataset, cell, budget):
    return ["rebuild_time/rebuild_time.json"]
