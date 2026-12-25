"""p77d-collect-baselines: copies the selected Aker and Proximity+ runs of the SPACEV scaling cells (p18b-scale-aker: full-stream
run and stage-1 prefix run per mode) and the request-stream statistics of every prep to the run folder, for the baseline check.
Read-only on the tuning results; untimed. Needs p18b-scale-aker. Result per cell and budget: selected.json, aker_full.json,
aker_prefix.json, prox_full.json, prox_prefix.json, stream_stats.json. Instance: the spacev instance."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "p77d-collect-baselines"
FILES = ("selected.json", "aker_full.json", "aker_prefix.json", "prox_full.json", "prox_prefix.json", "stream_stats.json")


def cells(dataset):
    return bs.scale_cells() if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    return []


def out_dir(cell, budget):
    return f"{common.RES}/collect_baselines{common.dry_tag()}/{cell}_b{budget:g}"


def real(path):
    """A dry run reads the real tuning results (it only copies them), so the dry tag is taken out of the input paths."""
    tag = common.dry_tag()
    return str(path).replace(tag, "") if tag else str(path)


def post(dataset, cell, budget, threads):
    out = out_dir(cell, budget)
    cmd = (f"{common.PY} simulations/approximate_hits/aker_real/collect_tuned.py {real(bs.tuned_path('aker', cell, budget))} "
           f"{real(bs.aker_tune_dir(10))} {out}")
    return [(f"{cell}_b{budget:g}_collect", cmd, f"{out}/stream_stats.json", [f"{out}/{f}" for f in FILES])]
