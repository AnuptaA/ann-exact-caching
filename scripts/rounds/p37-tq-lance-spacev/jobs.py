"""p37-tq-lance-spacev: p13-lance on TriviaQA for an instance that measures its own LanceDB latency (SPACEV).

Per cell first the latency steps (LanceDB single-client latency of the normal and the deep query, the depth curve, and the host
record that RECAL_OWN_LATENCY=1 asks for), then the p13-lance steps of both budgets. Run on an otherwise idle machine: the
latency steps time queries. Needs /dev/shm/venv-lance, the instance role for the LanceDB bucket and the lance labels
(results/backends/<cell>-lance/lance.npz and lance.json) and the S3 read counts of the depth curve (peer.py fetch-lance). The new
latency files are copied into the round's own step folder, which is what syncs to S3; the originals stay in S3 under
runs/final/backend/triviaqa and the files of other datasets are not touched."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p37-tq-lance-spacev"
LATENCY = "lance_latency|"
LANCE_PY = "/dev/shm/venv-lance/bin/python"
LANCE_ENV = "LANCE_BUCKET=recal-eval-aa LANCE_PREFIX=lance/triviaqa LANCE_REGION=us-east-1 LANCE_INSTANCE_ROLE=1 TMPDIR=/dev/shm/lance-tmp"
DEPTHS = "10 20 50 100 128 200 500"
DATASET = "triviaqa"


def _p13():
    spec = importlib.util.spec_from_file_location("p13_jobs", Path(__file__).parent.parent / "p13-lance" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RUN = RUN
    return mod


P13 = _p13()


def cells(dataset):
    """Per cell: a latency entry, then the budgets of p13-lance."""
    base = P13.cells(dataset)
    out = []
    for cell in dict.fromkeys(c for c, _ in base):
        entries = [(c, b) for c, b in base if c == cell]
        out += [(LATENCY + cell, entries[0][1])] + entries
    return out


def jobs(dataset, cell, budget, threads):
    return [] if cell.startswith(LATENCY) else P13.jobs(dataset, cell, budget, threads)


def latency_steps(cell):
    out = f"{common.RES}/timing_v6/{cell}-lance"
    marker = f"{out}/own_latency_done"
    run = f"mkdir -p /dev/shm/lance-tmp && {LANCE_ENV} PYTHONPATH=. {LANCE_PY} simulations/approximate_hits/lance"
    host = (f"{common.PY} -c \"import json,socket; "
            f"open('{out}/{common.LATENCY_PROVENANCE}','w').write(json.dumps({{'host': socket.gethostname()}}))\"")
    files = common.RUNS / RUN / DATASET / f"{cell}_lance_files"
    copy = f"mkdir -p {files} && cp -R {out}/. {files}/ && touch {files}/files_done"
    return [
        (f"{cell}_lance_latency", f"{run}/lance_backend.py latency --workload {cell} && touch {out}/normal_done",
         f"{out}/normal_done", []),
        (f"{cell}_lance_depth", f"{run}/lance_depth_latency.py --workload {cell} --depths {DEPTHS} --out {out}/depth && touch {out}/depth_done",
         f"{out}/depth_done", []),
        (f"{cell}_lance_host", f"{host} && touch {marker}", marker, []),
        (f"{cell}_lance_files", copy, f"{files}/files_done", []),
    ]


def post(dataset, cell, budget, threads):
    if cell.startswith(LATENCY):
        return latency_steps(cell[len(LATENCY):])
    return P13.post(dataset, cell, budget, threads)


def expected(dataset, cell, budget):
    return [] if cell.startswith(LATENCY) else P13.expected(dataset, cell, budget)
