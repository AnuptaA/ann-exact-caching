"""r15-lancebg: does a background deep-list fetch slow the foreground normal queries? Order-balanced rerun of r14 (warm-up pass, then 3 alone and with-deep pairs).
LanceDB, TriviaQA Zipf 0.6, on an idle instance: foreground normal queries alone, then with a deep query (R 100) started on a background pool by the share of queries that
would miss (1 - final-preset hit rate, r09 seeds 0,1,2 mean 0.296 -> 0.704), 1 and 4 foreground clients."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r15-lancebg"
CELL = "triviaqa-ip-0.6"
MISS_SHARE = 0.704
BUCKET = os.environ.get("RECAL_BUCKET", "$RECAL_BUCKET")
LANCE_ENV = (f"LANCE_INSTANCE_ROLE=1 LANCE_BUCKET={BUCKET} LANCE_PREFIX=lance/triviaqa LANCE_REGION=us-east-1 "
             "TMPDIR=/dev/shm/lance-tmp")
LANCE_PY = "/dev/shm/venv-lance/bin/python"


def cells(dataset):
    return [(CELL, 0.01)] if dataset == "triviaqa" else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    out = common.RUNS / RUN / dataset / "lance_bg_check"
    n = 20 if common.DRY else 400
    cmd = (f"mkdir -p /dev/shm/lance-tmp && {LANCE_ENV} {LANCE_PY} simulations/approximate_hits/lance/lance_bg_check.py "
           f"--workload {cell} --miss-share {MISS_SHARE} --n {n} --out {out}")
    return [("lance_bg_check", cmd, str(out / "lance_bg_check.json"), [])]


def expected(dataset, cell, budget):
    return ["lance_bg_check/lance_bg_check.json", "lance_bg_check/DONE"]
