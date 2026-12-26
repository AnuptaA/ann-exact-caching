"""pbc4-aker-bytecheck: the T sweep, k sweep, drift-stream and vector-only runs of p03-aker and p03b-aker-k100, rerun untimed at
their tuned settings (no retuning) with the byte check of the final cache against M.

The p03 runs stopped before the byte check could read the final cache status. TriviaQA is not rerun: its runs on the second
instance already carry the status; there only the library check runs. Every dataset starts with a library check
(preflight.py): the runs must load the Aker build of p03, not the vendored build of later commits."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "pbc4-aker-bytecheck"
DATASETS = ("spacev", "laion", "medrag", "triviaqa")
HERE = f"scripts/rounds/{RUN}"
MODES = ("prox", "aker")     # aker mode runs on the rebuilt aker_init library only if the preflight accepts it


def cells(dataset):
    return [c for c in bs.BUDGETS.get(dataset, []) if c in bs.DECISION][:1 if dataset == "triviaqa" else None] if dataset in DATASETS else []


def jobs(dataset, cell, budget, threads):
    return []


def root(dataset):
    return common.RUNS / RUN / dataset


def variants(cell, budget):
    """(T, k, stream, vector_only) after the stationary one. A dry run takes one T, one k and the drift stream."""
    if cell.startswith("triviaqa"):
        return []
    out = [(t, 10, "trace", False) for t in (bs.TSWEEP_T[:1] if common.DRY else bs.TSWEEP_T)]
    if (cell, budget) in bs.VARYK_CELLS:
        out += [(bs.T0, k, "trace", False) for k in (bs.VARYK_K[1:2] if common.DRY else bs.VARYK_K)]
    if cell in bs.DRIFT:
        out.append((bs.T0, 10, bs.DRIFT[cell], False))
    out.append((bs.T0, 10, "trace", True))
    return out


def run_name(cell, budget, mode, T, k, stream, vec):
    tail = ("_vectoronly" if vec else "") + ("" if stream == "trace" else f"_{stream}")
    tail += ("" if T == bs.T0 else f"_T{T:g}") + ("" if k == 10 else f"_k{k}")
    return f"{cell}_b{budget:g}_{mode}_untimed{tail}"


def out_dir(dataset, name):
    return root(dataset) / name / "out"


def preflight_step(dataset):
    out = root(dataset) / "preflight"
    return ("preflight", f"{common.PY} {HERE}/preflight.py --modes {','.join(MODES)} --out {out}", str(out / "preflight.json"), [str(out / "preflight.json")])


def run_step(dataset, cell, budget, mode, T, k, stream, vec):
    name = run_name(cell, budget, mode, T, k, stream, vec)
    out = out_dir(dataset, name)
    cmd = (f"{common.PY} {HERE}/run_one.py --mode {mode} --cell {cell} --budget {budget:g} --T {T:g} --k {k} --stream {stream}"
           f"{' --vec' if vec else ''} --preflight {root(dataset) / 'preflight'} --out {out}")
    return (name, cmd, str(out / "bytes_check.json"), [])


def post(dataset, cell, budget, threads):
    steps = [preflight_step(dataset)]
    for T, k, stream, vec in variants(cell, budget):
        steps += [run_step(dataset, cell, budget, mode, T, k, stream, vec) for mode in MODES]
    return steps


def expected(dataset, cell, budget):
    out = []
    for T, k, stream, vec in variants(cell, budget):
        for mode in MODES:
            d = out_dir(dataset, run_name(cell, budget, mode, T, k, stream, vec))
            out += [str(d / "aker.json"), str(d / "bytes_check.json")]
    return out
