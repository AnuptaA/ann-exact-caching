"""p10b-ablations: p10-ablations on the current arm set (the bars of the paper's ablation figure that have a switch, plus the
4-bit shell codes), under a new name. SPACEV and MedRAG already ran four of these arms in p10-ablations with the same switches
(nodebt, noshell, nocal, sq4); they run only the other five here (ballk, bestball, nocalib, oracle, exact). LAION runs all nine.
TriviaQA ran the full set in p27-tq-on-medrag."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

RUN = "p10b-ablations"
DONE_IN_P10 = ("nodebt", "noshell", "nocal", "sq4")
REUSED_ON = ("spacev", "medrag")


def _p10():
    spec = importlib.util.spec_from_file_location("p10_jobs", Path(__file__).parent.parent / "p10-ablations" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P10 = _p10()
ALL_ARMS = P10.arms


def arms(cell):
    out = ALL_ARMS(cell)
    if cell.startswith(REUSED_ON):
        out = {name: extra for name, extra in out.items() if name not in DONE_IN_P10}
    return out


P10.RUN, P10.arms = RUN, arms


def cells(dataset):
    return P10.cells(dataset)


def jobs(dataset, cell, budget, threads):
    return P10.jobs(dataset, cell, budget, threads)


def expected(dataset, cell, budget):
    return P10.expected(dataset, cell, budget)
