"""m02-memory: m01-memory on the other two datasets, TriviaQA 0.6 at 1% and MedRAG at 0.1% (one cell per instance), checked against
the audited logical byte models of baseline_settings.py. Per cell and system: process memory at the end of the 20,000-request warm-up and at the end of the replayed stream,
against the same process with an empty cache.
  recal      online_sim.py, final preset, --mem-report: anonymous memory before the cache exists / after it is built / warm-up end / end,
             next to the bytes charged by component and the uncharged working state (the candidate vectors, labels and credits)
  aker       real Aker (init-fraction build, alpha_T 0.25), pool slots from the byte budget, mem_aker.py (also the library's own total)
  prox       Proximity+ (global threshold 0.05 x median NN distance), same harness
  qvcache    official QVCache (deterministic build, container) at regions 16 x 8 and 32 x 16, qv_real.py --mem-report (process and cgroup)
Excluded in every system: the raw database and the answer file (memory-mapped, file-backed pages), and what the process holds before the
cache exists. report.py compares each measurement with the charge (vectors at native precision) and with the logical bytes of
the structures as stored (float32 vectors), and reports the unexplained share; it proposes no constants.
Steps run one at a time on an otherwise idle instance."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "m02-memory"
CELLS = {"triviaqa": [("triviaqa-ip-0.6", 0.01)], "medrag": [("medrag-ip-100k", 0.001)]}
QV_QUERIES = 60000
PROX_FRAC = 0.05
INIT_FRAC = 0.02
ALPHA_T = 0.25
SETTINGS = f"{common.PY} scripts/rounds/baseline_settings.py"
SIM = f"{common.PY} simulations/approximate_hits"
ROUNDS = Path(__file__).parent.parent


def _module(round_name):
    spec = importlib.util.spec_from_file_location(round_name.replace("-", "_"), ROUNDS / round_name / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cells(dataset):
    return CELLS.get(dataset, [])


def jobs(dataset, cell, budget, threads):
    return []


def step_dir(dataset, cell, name):
    return common.RUNS / RUN / dataset / f"{cell}_{name}"


def max_requests():
    return common.DRY_QUERIES if common.DRY else None


def recal_step(dataset, cell, budget):
    out = step_dir(dataset, cell, "recal")
    sets = ["preset=final"] + common.base_sets(cell, budget, out, common.DRY_QUERIES if common.DRY else QV_QUERIES, 8, seed=0)
    sets.append(f"mem_report={out}/mem_recal.json")
    cmd = f"mkdir -p {out} && {common.run_command(sets)}"
    return (f"{cell}_recal", cmd, str(out / "ogreedy.json"), [])


def aker_env(mode):
    boost = f"{bs.TP}/boost-install/lib:{bs.TP}/faiss-install/lib64"
    if mode == "prox":
        return f"OMP_NUM_THREADS=1 LD_LIBRARY_PATH={bs.TP}/aker_prox/build/lib:{boost}"
    return (f"OMP_NUM_THREADS=1 LD_LIBRARY_PATH={bs.TP}/aker_init/build/lib:{boost} AKER_SHIM=libakershim_init.so "
            f"AKER_INIT_FRAC={INIT_FRAC}")


def aker_step(dataset, cell, budget, mode):
    out = step_dir(dataset, cell, mode)
    limit = f" --max-requests {max_requests()}" if max_requests() else ""
    knob = f"--prox-frac {PROX_FRAC}" if mode == "prox" else f"--alpha-tighten {ALPHA_T}"
    cmd = (f"export PF=$({SETTINGS} pool-frac {cell} {budget:g} 10) && test -n \"$PF\" && mkdir -p {out} && "
           f"{aker_env(mode)} {common.PY} simulations/approximate_hits/aker_real/mem_aker.py --prep {common.RES}/online/{cell} "
           f"--pool-frac $PF --backend-file {bs.backend_file(cell)} --backend-target 0.95 {knob} --out {out}/mem_{mode}.json{limit}")
    return (f"{cell}_{mode}", cmd, str(out / f"mem_{mode}.json"), [])


def qv_steps(dataset, cell, budget):
    d = bs.qv_cell_dir(cell, budget)
    queries = common.DRY_QUERIES if common.DRY else QV_QUERIES
    names = [f"mem_r{dims}x{buckets}" for dims, buckets in ((16, 8), (32, 16))]
    keep = [str(d / "runs" / f"{n}{tail}.json") for n in names for tail in ("", "_mem")]
    run = f"{bs.qv_env(10, bs.QV_TUNE_CPUSET)} {SIM}/qv_mem.py {cell}:{budget:g} --max-queries {queries}"
    return [(f"{cell}_qvcell", f"{SETTINGS} qv-cell {cell} {budget:g} 10 && touch {bs.qv_cell_marker(cell, budget, 10)}",
             bs.qv_cell_marker(cell, budget, 10), []),
            (f"{cell}_qvcache", run, str(d / "runs" / f"{names[-1]}.json"), keep)]


def report_step(dataset, cell, budget):
    out = step_dir(dataset, cell, "report")
    cmd = f"{common.PY} scripts/rounds/m02-memory/report.py {common.RUNS / RUN / dataset} {cell} {budget:g} --out {out}"
    return (f"{cell}_report", cmd, str(out / "memory_table.json"), [])


def post(dataset, cell, budget, threads):
    aker = _module("f07-aker")
    qvcache = _module("f07-qvcache")
    return ([("build_aker", "bash scripts/rounds/baseline_build_aker.sh", aker.BUILD_MARKER, []), qvcache.post_build(),
             recal_step(dataset, cell, budget), aker_step(dataset, cell, budget, "aker"), aker_step(dataset, cell, budget, "prox")]
            + qv_steps(dataset, cell, budget) + [report_step(dataset, cell, budget)])


def expected(dataset, cell, budget):
    d = bs.qv_cell_dir(cell, budget) / "runs"
    return ([f"{cell}_recal/mem_recal.json", f"{cell}_recal/ogreedy.json", f"{cell}_aker/mem_aker.json", f"{cell}_prox/mem_prox.json"]
            + [f"{cell}_qvcache/{n}{t}.json" for n in ("mem_r16x8", "mem_r32x16") for t in ("", "_mem")]
            + [f"{cell}_report/memory_table.json", f"{cell}_report/memory_table.md", f"{cell}_report/memory_table.csv",
               str(d.parent / "cell.json")])
