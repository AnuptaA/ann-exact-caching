"""Identity rounds for the v14 tag: one stored state-counted run is rerun with its stored sets (same budget, flags and threads)
and its output is compared with the stored output (identity_compare.py).

identity_v14_sets.json holds each stored job's sets and command from its job.json; only out= changes."""
import json
from pathlib import Path

import common

SPEC = json.loads((Path(__file__).parent / "identity_v14_sets.json").read_text())
HERE = "scripts/rounds"


def export(ns, run, names):
    entries = {n: SPEC[n] for n in names}

    def cells(dataset):
        return [(e["cell"], e["budget"]) for e in entries.values() if e["dataset"] == dataset]

    def entry(dataset, cell):
        return next(n for n, e in entries.items() if e["dataset"] == dataset and e["cell"] == cell)

    def jobs(dataset, cell, budget, threads):
        name = entry(dataset, cell)
        sets = [f"out={common.RUNS / run / dataset / name}" if s.startswith("out=") else s for s in entries[name]["sets"]]
        return [(name, sets)]

    def post(dataset, cell, budget, threads):
        name = entry(dataset, cell)
        e = entries[name]
        new = common.RUNS / run / dataset / name / "ogreedy.json"
        out = common.RUNS / run / dataset / f"{name}_identity" / "identity.json"
        stored = f"runs/final/{e['stored_round']}/{e['s3_label']}/{name}/ogreedy.json"
        cmd = f"{common.PY} {HERE}/identity_compare.py --stored-s3 {stored} --new {new} --out {out}"
        return [(f"{name}_identity", cmd, str(out), [])]

    def expected(dataset, cell, budget):
        name = entry(dataset, cell)
        return [f"{name}/ogreedy.json", f"{name}_identity/identity.json"]

    ns.update(cells=cells, jobs=jobs, post=post, expected=expected, STOP_ON_FAILURE=False)
