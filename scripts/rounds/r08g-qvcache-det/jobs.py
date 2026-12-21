"""r08g-qvcache-det: r08f-qvcache-det rerun; the check now prints the container output when a run fails. Builds the deterministic QVCache (upstream 39731c6 + third_party_patches/qvcache-det) in Docker and runs the
determinism check (a small stream twice, identical hits and retention). Runs on one instance (laion); no simulator runs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r08g-qvcache-det"
DIR = "third_party_patches/qvcache-det"
MARKER = f"{common.RES}/qvcache_det/ok"


def cells(dataset):
    return [("rc-diffusiondb", 0.01)] if dataset == "laion" else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    cmd = (f"command -v docker && docker info > /dev/null && bash {DIR}/build.sh && {common.PY} {DIR}/check_determinism.py "
           f"&& mkdir -p {common.RES}/qvcache_det && touch {MARKER}")
    return [("qvcache_det", cmd, MARKER, [])]
