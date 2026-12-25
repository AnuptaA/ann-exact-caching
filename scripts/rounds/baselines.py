"""Commands for the baseline arms (Aker, Proximity+, QVCache) of the Phase 5 rounds.

Tuned settings come from Phase 7 (baseline_settings.merge_tuned): RES/baselines/tuned_settings.json, a dict keyed "<cell>|<budget>"
(budget as %g) with
  aker:    {"series": "init_at<alpha_T>[_al<alpha_L>][_fs<efSearch>_fc<efConstruction>]", "frac": <initial threshold fraction>,
            "pool_frac": <pool slots / N from the byte budget>}
  prox:    {"series": "prox[_fs.._fc..]", "frac": <threshold fraction>, "pool_frac": ...}
  qvcache: {"D", "mini", "p", "pca_dim", "buckets", "memory_L", "strategy"}
A missing file or key stops a real run; a dry run uses DEFAULTS and says so.
Environment: TP (default ~/third_party: aker_init, aker_prox, boost-install, faiss-install, as baseline_build_aker.sh leaves them),
RECAL_ANN_PY (python of throughput_replay.py, default .venv-ann/bin/python), QV_DIR and RECAL_QV_TIMED_CPUSET (baseline_settings).
"""
import json
import os
import shlex
from pathlib import Path

import baseline_settings as bs
import common

TUNED = f"{common.RES}/baselines/tuned_settings.json"
DEFAULTS = {
    "aker": {"series": "init_at0.25", "frac": 0.01},
    "prox": {"frac": 0.05},
    "qvcache": {"D": 0.15, "mini": 2, "p": 0.5, "pca_dim": 16, "buckets": 8, "memory_L": 128,
                "strategy": "SEQUENTIAL_LRU_ADAPTIVE"},
}
AKER_HOME = bs.TP
AKER_LIBS = f"{bs.TP}/boost-install/lib:{bs.TP}/faiss-install/lib64"


def tuned(cell, budget):
    key = f"{cell}|{budget:g}"
    path = common.REPO / TUNED
    if path.exists():
        data = json.loads(path.read_text())
        if key in data:
            return data[key]
    if common.DRY:
        print(f"dry run: no tuned baseline settings for {key} in {TUNED}; using the defaults", flush=True)
        return DEFAULTS
    raise SystemExit(f"no tuned baseline settings for {key} in {TUNED} (written by the Phase 7 round)")


def aker_env(mode, frac, series=None):
    """Environment prefix that selects the Aker or Proximity+ library build (and the filter's ef values of a tuned variant)."""
    filt = "".join(f" {k}={v}" for k, v in bs.aker_series.env(series or ("prox" if mode == "prox" else "init_at0.25")).items())
    if mode == "prox":
        return f"OMP_NUM_THREADS=1 LD_LIBRARY_PATH={AKER_HOME}/aker_prox/build/lib:{AKER_LIBS}{filt}"
    return (f"OMP_NUM_THREADS=1 LD_LIBRARY_PATH={AKER_HOME}/aker_init/build/lib:{AKER_LIBS} "
            f"AKER_SHIM=libakershim_init.so AKER_INIT_FRAC={frac}{filt}")


def eval_aker_command(mode, setting, prep, budget, delta, out, extra=()):
    """The authors' library on its own (eval_aker_real.py), as in the reference update runs: inserts and deletes reach it as they happen."""
    args = ["--prep", prep, "--budget", str(budget), "--delta", str(delta), "--out", out, *extra]
    series = setting.get("series", "prox" if mode == "prox" else "init_at0.25")
    sp = bs.aker_series.parse(series)
    if mode == "prox":
        args += ["--prox-frac", str(setting["frac"])]
    else:
        args += ["--alpha-tighten", f"{sp['at']:g}", "--alpha-loosen", f"{sp['al']:g}"]
    if setting.get("pool_frac") is not None:
        args += ["--pool-frac", str(setting["pool_frac"])]
    py = common.PY
    return (f"mkdir -p {shlex.quote(str(Path(out).parent))} && PYTHONPATH=. {aker_env(mode, setting.get('frac'), series)} "
            f"{py} -u simulations/approximate_hits/aker_real/eval_aker_real.py " + " ".join(args))


def qv_drift_command(cell, budget, stream, out_dir, warmup, prep, backend_file, max_queries=0, timed=True):
    """QVCache on a drift stream (docker image qvcache-vldb26, timed unless timed is False): scripts/rounds/baseline_runs.py qv-drift,
    on the setting tuned by p04-qvcache (its folder is baseline_settings.qv_res(): dry runs have their own)."""
    return (f"QV_DIR={bs.QV_DIR} QV_CPUSET={bs.QV_TIMED_CPUSET if timed else bs.QV_TUNE_CPUSET} {common.PY} scripts/rounds/baseline_runs.py qv-drift --cell {cell} --budget {budget} --stream {stream} "
            f"--out {out_dir} --prep {prep} --backend-file {backend_file} --qv-res {bs.qv_res()}" + (f" --warmup {warmup}" if warmup else "")
            + (f" --max-queries {max_queries}" if max_queries else "") + ("" if timed else " --untimed"))


def replay_command(cell, stream, arms, k_deep, out, n=1000000):
    """Closed-loop replay of the timed arms (16 clients, 8 DiskANN processes), per batch of 1,000 requests."""
    ann_py = os.environ.get("RECAL_ANN_PY", ".venv-ann/bin/python")
    arm_args = " ".join(f"--arm {a}" for a in arms)
    return (f"PYTHONPATH=. {ann_py} simulations/approximate_hits/throughput_replay.py --workload {cell} {arm_args} --clients 16 "
            f"--backend-procs {os.environ.get('RECAL_REPLAY_PROCS', '8')} --n {n} --io-complete --k-deep {k_deep} --stream-name {stream} --per-batch 1000 --out {out}")
