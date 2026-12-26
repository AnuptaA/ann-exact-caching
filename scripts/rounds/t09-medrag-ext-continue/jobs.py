"""t09-medrag-ext-continue: MedRAG 0.03% QVCache, the extended confirm continued from where pbcd2-qvcache-retune stopped (its cap of
12 candidates) until a setting meets the floor or the candidates run out. Runs the candidates in the same prefix order; full runs
that exist and candidates already dropped as infeasible are not repeated. Writes final_ext2.json and
ext_tried_ext2.json (number of settings tried, whether any passed). A passing setting that differs from the old result gets its
single-client timed run."""
import importlib.util
from pathlib import Path

HERE_DIR = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("t09_base", HERE_DIR / "pbcc2-qvcache-retune" / "jobs.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

bs, common, P04 = base.bs, base.common, base.P04
RUN = "t09-medrag-ext-continue"
CELL = ("medrag-ip-100k", 0.0003)
SUFFIX = "_ext2"
STOP_ON_FAILURE = True


def cells(dataset):
    return [CELL] if dataset == "medrag" else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    key = f"{cell}_b{budget:g}"
    c = f"{cell}:{budget:g}"
    w = P04.workers(dataset)
    with base.untagged():
        d = bs.qv_cell_dir(cell, budget)
        env = bs.qv_env(10, bs.QV_TUNE_CPUSET)
        final_args = P04.final_args(bs.T0)
        timed = base.changed_timed(c, d, d / "final.json", d / f"final{SUFFIX}.json", SUFFIX) + " --require-meets"
    final = d / f"final{SUFFIX}.json"
    tried = d / f"ext_tried{SUFFIX}.json"
    confirm = (f"{env} {base.SIM}/qv_det_final.py {c} --workers {w} --until-floor --max-confirm 1000 "
               f"--out-suffix {SUFFIX}{final_args}")
    return [(f"{key}_extcontinue", confirm, str(final), [str(final), str(tried)]),
            (f"{key}_ext2_timed", f"{timed} && touch {d}/TIMED{SUFFIX}", f"{d}/TIMED{SUFFIX}", [])]


def expected(dataset, cell, budget):
    return []
