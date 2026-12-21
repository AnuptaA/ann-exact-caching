#!/usr/bin/env python3
"""Measures Aker's physical entries and aliases per pooled object of one cell, budget and K on the tuning prefix.

One eval_aker_real.py run at a nominal pool size; the status text of the result gives the counts. The ratios size the pool
of the tuning and timed runs (aker_bytes.pool_slots) so that pool, entries and aliases together cost the budget.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aker_bytes  # noqa: E402

CALIB_FILE = "CALIB.json"
INIT_FRAC, ALPHA_TIGHTEN, ALPHA_LOOSEN = 0.02, 0.25, 1.1


def eval_cmd(py, repo, prep, budget, k, out, nominal_frac, max_requests, backend_file=None, backend_target="0.95"):
    cmd = [py, "-u", "simulations/approximate_hits/aker_real/eval_aker_real.py", "--prep", str(prep), "--budget", str(budget),
           "--delta", "0", "--stream", "trace", "--out", str(out), "--k", str(k), "--pool-frac", f"{nominal_frac:.8f}",
           "--max-requests", str(max_requests), "--warmup", str(max_requests // 5),
           "--alpha-tighten", str(ALPHA_TIGHTEN), "--alpha-loosen", str(ALPHA_LOOSEN)]
    if backend_file:
        cmd += ["--backend-file", str(backend_file), "--backend-target", backend_target]
    return cmd


def eval_env(tp, repo):
    tp = Path(tp)
    boost = f"{tp}/boost-install/lib:{tp}/faiss-install/lib64"
    return dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=str(repo), LD_LIBRARY_PATH=f"{tp}/aker_init/build/lib:{boost}",
                AKER_SHIM="libakershim_init.so", AKER_INIT_FRAC=str(INIT_FRAC))


def calibrate(stamp, out_dir, cmd, env, repo):
    """Runs cmd, reads the status of its result and writes CALIB.json (stamp, counts, ratios) in out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = out_dir / "calib_run.json"
    result.unlink(missing_ok=True)
    with open(out_dir / "calib_run.log", "w") as lf:
        rc = subprocess.run(cmd, cwd=repo, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not result.exists():
        raise SystemExit(f"Aker calibration failed (rc {rc}), see {out_dir / 'calib_run.log'}")
    status = aker_bytes.parse_status(json.loads(result.read_text())["status"])
    calib = dict(stamp=stamp, status=status, **aker_bytes.ratios_of(status))
    (out_dir / CALIB_FILE).write_text(json.dumps(calib, indent=1))
    return calib


def load(out_dir, stamp):
    """The stored calibration when its stamp equals stamp, else None."""
    f = Path(out_dir) / CALIB_FILE
    if not f.exists():
        return None
    calib = json.loads(f.read_text())
    return calib if calib.get("stamp") == stamp else None
