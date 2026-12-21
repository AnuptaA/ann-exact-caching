"""e00-qvregions: QVCache region count against its settings on a SPACEV 0.6 prefix (40,000 requests), the points the logical-bytes
rule leaves at that count, and the hit rate and retention there (qv_regions_probe.py). One cell, SPACEV instance only. Needs the
qvcache-vldb26 image built by f07-qvcache (build_qvcache) and the cell's prep and DiskANN labels."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

CELL, BUDGET = "spacev-aker-0.6", 0.01
SETTINGS = f"{common.PY} scripts/rounds/baseline_settings.py"
SIM = f"{common.PY} simulations/approximate_hits"
RES = f"{common.RES}/{bs.E00_RES}/{CELL}/b{BUDGET:g}"


def cells(dataset):
    return [(CELL, BUDGET)] if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    env = f"QV_DIR={bs.QV_DIR} QV_RES={bs.E00_RES} QV_PCA_SAMPLE_RATE=10 QV_CPUSET={bs.QV_TUNE_CPUSET}"
    return [(f"{cell}_e00cell", f"{SETTINGS} qv-cell-e00 {cell} {budget:g}", f"{RES}/cell.json", []),
            (f"{cell}_e00probe", f"{env} {SIM}/qv_regions_probe.py {cell}:{budget:g}", f"{RES}/regions_probe.json",
             [f"{RES}/regions_probe.json", f"{RES}/regions_probe.md"])]


def expected(dataset, cell, budget):
    return [f"{RES}/regions_probe.json", f"{RES}/regions_probe.md"]
