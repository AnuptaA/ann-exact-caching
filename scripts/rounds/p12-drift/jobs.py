"""p12-drift: workload drift with the final preset, one stream per dataset (SPACEV Zipf 0.6 multishift; TriviaQA Zipf 0.6, LAION and
MedRAG shift), 1% (MedRAG 0.1%), DiskANN labels, R = 100. Ours: none (recalibration only) and debt (the final design: damage budget
stop). One seed (0): the oracle lines (stationary stream of each phase) run in
parallel; the timed runs, the baselines and the closed-loop replay per batch of 1,000 requests run serially after. The extra shifts
(gradual, unservable) are p21-drift-extra.
Baselines: timed Aker and Proximity+ on the drift stream come from the timed-Aker round (common.aker_timed_run; run it first; the replay reads its outputs) and QVCache
(docker) runs here, on the setting tuned by p04-qvcache. The oracle needs the stream key "shift" (phase_shift), so SPACEV's multishift has none."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baselines
import common

RUN = "p12-drift"
SUFFIX = ""         # set by a rerun round: names of the QVCache and replay steps
OURS_RUN = None     # set by a rerun round: the round whose ReCal drift runs are reused
DRIFT = {"spacev": ("spacev-aker-0.6", 0.01, "multishift"), "triviaqa": ("triviaqa-ip-0.6", 0.01, "shift"),
         "laion": ("rc-diffusiondb", 0.01, "shift"), "medrag": ("medrag-ip-100k", 0.001, "shift")}
DEBT_OFF = ["debt_budget=0", "debt_auto=False"]
HOLD = ["detect=score", "drift_queries=1000", "min_ref=1000", "alarm_audit_span=1000", "alarm_mode=hold"]
VARIANTS = {"none": DEBT_OFF, "debt": []}      # the lines of the drift figure; hold is p21-drift-extra's
ORACLE_WARMUP = 20000
DRY_QUERIES = 60000
DRY_REPLAY_N = 3000
R = 100


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VARIANT = _module("r04-deeplist").variant


def cells(dataset):
    cell, budget, _ = DRIFT[dataset]
    return [(cell, budget)]


def stream_of(cell):
    return next(s for c, _, s in DRIFT.values() if c == cell)


def lat_file(cell, stream):
    """DiskANN latencies of the stream (a shifted-stream file when the backend timing left one), as p03-aker takes them."""
    shifted = f"{common.RES}/timing_v6/{cell}/backend_s50_{stream}_lat.npy"
    if (common.REPO / shifted).exists() and not common.own_latency():
        return shifted
    return f"{common.RES}/timing_v6/{cell}/backend_s50_lat.npy"


def timed(dataset):
    """Only SPACEV's drift stream is timed (throughput replay); the other datasets report hit rate, recall of hits and debt per batch."""
    return dataset == "spacev"


def phase7_aker(dataset, cell, budget, mode, stream):
    """The Aker or Proximity+ run of p03-aker on this stream: timed (the timed-Aker round) for SPACEV; for the others the untimed
    run of p03-aker, or the timed one an earlier p03-aker left (same hit rate and recall)."""
    names = [f"{cell}_b{budget:g}_{mode}_{kind}_{stream}" for kind in ("timed", "untimed")]
    roots = [common.aker_timed_run(dataset)] if timed(dataset) else ["p03-aker"]
    paths = [common.RUNS / root / dataset / name / "out" / "aker.json" for root in roots for name in names]
    return next((p for p in paths if p.exists()), paths[0])


def run_dir(dataset, name):
    return common.RUNS / RUN / dataset / name


def base(dataset, cell, budget, name, threads, seed, labels=True):
    queries = DRY_QUERIES if common.DRY else None
    return common.base_sets(cell, budget, run_dir(dataset, name), queries, threads, seed=seed, labels=labels,
                            variant=VARIANT(dataset))


def jobs(dataset, cell, budget, threads):
    baselines.tuned(cell, budget)     # fail before the runs when an input of the timed part is missing
    stream = stream_of(cell)
    if timed(dataset) and not common.own_latency() and not (common.REPO / lat_file(cell, stream)).exists():
        raise SystemExit(f"no DiskANN latency file for {cell}: {lat_file(cell, stream)}")
    out = []
    if stream == "shift":
        for phase in ("A", "B"):
            name = f"{cell}_oracle{phase}_s0"
            sets = base(dataset, cell, budget, name, threads, 0) + [f"stream=shift{phase}", f"warmup={ORACLE_WARMUP}"]
            out.append((name, ["preset=final"] + sets))
    return out


def timed_name(cell, arm, dataset="spacev"):
    return f"{cell}_{arm}_{'timed_' if timed(dataset) else ''}s0"


def qv_name(cell, dataset):
    return f"{cell}_qvcache_{'timed' if timed(dataset) else 'drift'}{SUFFIX}"


def post(dataset, cell, budget, threads):
    stream = stream_of(cell)
    is_timed = timed(dataset)
    arms = {mode: phase7_aker(dataset, cell, budget, mode, stream) for mode in ("aker", "prox")}
    absent = [str(p) for p in arms.values() if not p.exists()]
    if absent:
        raise SystemExit(f"Aker / Proximity+ drift runs of p03-aker or the timed-Aker round are missing (run it first): {absent}")
    sets_timing = ["log_served=True", f"stream={stream}"]
    steps = []
    if is_timed:
        lat = lat_file(cell, stream)
        if not common.own_latency() and not (common.REPO / lat).exists():
            raise SystemExit(f"no DiskANN latency file for {cell}: {lat}")
        sets_timing = [f"timing_compose={lat}", "timing_every=1", "timing_compose_every=50"] + sets_timing
        steps = common.own_latency_steps(cell)
    replay = ["none"]
    for variant, extra in VARIANTS.items():
        name = timed_name(cell, f"drift_{variant}", dataset)
        out = run_dir(dataset, name)
        if OURS_RUN:
            replay.append(f"ours_{variant}={common.RUNS / OURS_RUN / dataset / name / 'ogreedy.json'}")
            continue
        sets = base(dataset, cell, budget, name, threads, 0) + sets_timing + extra
        steps.append((name, common.run_command(["preset=final"] + sets), str(out / "ogreedy.json"), []))
        replay.append(f"ours_{variant}={out / 'ogreedy.json'}")
    replay += [f"{mode}={path}" for mode, path in arms.items()]
    name = qv_name(cell, dataset)
    out = run_dir(dataset, name)
    queries = DRY_QUERIES if common.DRY else 0
    cmd = baselines.qv_drift_command(cell, budget, stream, out, None, f"{common.RES}/online/{cell}",
                                     f"{common.RES}/backends/{cell}/diskann.npz", queries, timed=is_timed)
    steps.append((name, cmd, str(out / "runs" / "qv.json"), []))
    replay.append(f"qvcache={out / 'runs' / 'qv.json'}")
    if not is_timed:
        return steps
    name = f"{cell}_replay{SUFFIX}"
    out = run_dir(dataset, name) / "replay.json"
    steps.append((name, baselines.replay_command(cell, stream, replay, R, out, DRY_REPLAY_N if common.DRY else 1000000),
                  str(out), []))
    return steps


def expected(dataset, cell, budget):
    """Files (relative to RUNS/p12-drift/<dataset>) of a complete cell; the timed Aker and Proximity+ files are p03-aker's."""
    files = []
    for variant in VARIANTS:
        run = timed_name(cell, f"drift_{variant}", dataset)
        files += [] if OURS_RUN else [f"{run}/ogreedy.json", f"{run}/DONE"]
    if stream_of(cell) == "shift" and not OURS_RUN:
        for phase in ("A", "B"):
            files += [f"{cell}_oracle{phase}_s0/ogreedy.json", f"{cell}_oracle{phase}_s0/DONE"]
    files += [f"{qv_name(cell, dataset)}/runs/qv.json", f"{qv_name(cell, dataset)}/DONE"]
    if timed(dataset):
        files += [f"{cell}_replay{SUFFIX}/replay.json", f"{cell}_replay{SUFFIX}/DONE"]
    return files
