"""p66-qvtimed-upload: copies the QVCache timed recordings (runs/timed_<setting>.json) of p64-qvcache-newbudgets to
<S3 base>/qvcache-timed/<dataset>/<cell>_b<budget>/, where the latency tables read them. Copy only; nothing is timed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common
import newbudgets

RUN = "p66-qvtimed-upload"
cells = newbudgets.cells


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    d = bs.qv_cell_dir(cell, budget)
    dst = f"{common.S3}/qvcache-timed/{dataset}/{cell}_b{budget:g}/"
    marker = f"{d}/UPLOADED"
    cmd = (f"ls {d}/runs/timed_*.json > /dev/null && aws s3 cp {d}/runs {dst} --recursive --exclude '*' --include 'timed_*.json' "
           f"--only-show-errors && touch {marker}")
    return [(f"{cell}_b{budget:g}_qvtimed_upload", cmd, marker, [])]


def expected(dataset, cell, budget):
    return []
