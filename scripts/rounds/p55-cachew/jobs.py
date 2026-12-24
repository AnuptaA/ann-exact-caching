"""p55-cachew: does the throughput replay depend on the number of cache workers?

The p06b replays use one cache thread (throughput_replay.py default); jd's replays used 8 cache workers and replayed only the
last 10,000 requests. For LAION 10% and MedRAG 0.3% (the cell and budget of p06b-replay) this round replays ReCal (the same
ours@<b> recording as p06b) with 8 cache processes:
  <cell>_replay_w8_full         arm ours@<b>, the full stream (p06b's one-thread run of the same arm is the comparison)
  <cell>_replay_last10k_w0      arms none and ours@<b>, the last 10,000 requests, one cache thread
  <cell>_replay_last10k_w8      the same, 8 cache processes
The last-10,000 pair is jd's replay window, an extra; none is replayed there because the window's DiskANN-alone rate is needed.
Timed: run it with nothing else on the machine. Inputs are the p01e-latency outputs (ours recording, nodes_check)."""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p55-cachew"
STOP_ON_FAILURE = True
WINDOW = 10000
WORKERS = 8
CELLS = {"laion": ("rc-diffusiondb", 0.1), "medrag": ("medrag-ip-100k", 0.003)}


def _f01():
    spec = importlib.util.spec_from_file_location("f01_latency", Path(__file__).parent.parent / "p01e-latency" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F01 = _f01()


def cells(dataset):
    return [CELLS[dataset]] if dataset in CELLS else []


def jobs(dataset, cell, budget, threads):
    return []


def window_skip(ours):
    """Recorded requests to skip so that the replay covers the last WINDOW requests of the recording."""
    if common.DRY:
        return 1000
    return len(json.loads(Path(ours).read_text())["timing"]["hit"]) - WINDOW


def post(dataset, cell, budget, threads):
    ours = F01.root(dataset) / f"{cell}_b{budget:g}_ours" / "ogreedy.json"
    arm = f"ours@{budget:g}={ours}"
    check = F01.check_path(dataset, cell)
    window = 1000 if common.DRY else WINDOW
    runs = [
        ("w8_full", ["--arm", arm, "--cache-workers", WORKERS], []),
        ("last10k_w0", ["--arm", "none", "--arm", arm, "--n", window, "--skip", window_skip(ours)], []),
        ("last10k_w8", ["--arm", "none", "--arm", arm, "--n", window, "--skip", window_skip(ours),
                        "--cache-workers", WORKERS], []),
    ]
    steps = []
    for label, extra, keep in runs:
        name = f"{cell}_replay_{label}"
        out = common.RUNS / RUN / dataset / name / "replay.json"
        args = ["replay", "--cell", cell, "--out", out, "--check", check] + extra
        steps.append((name, F01.drv(*args), str(out), keep))
    return steps


def expected(dataset, cell, budget):
    return [f"{cell}_replay_{label}/{f}" for label in ("w8_full", "last10k_w0", "last10k_w8") for f in ("replay.json", "DONE")]
