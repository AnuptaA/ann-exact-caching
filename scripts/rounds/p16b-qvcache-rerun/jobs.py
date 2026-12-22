"""p16b-qvcache-rerun: the steps of p04-qvcache that failed for spacev-aker-0.99 at 1% (all other p04 steps are skipped by their markers).

At that cell every uncapped QVCache candidate outgrows the 10 MB budget on the full stream (region records), so p04 found no feasible
final setting. qv_det_final.py now confirms the region-capped candidates of the same tuning grid when that happens. Memory charging is
unchanged. Outputs go to the p04-qvcache folders. The name sorts after p16-scale-prep, which was running when this was published."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

spec = importlib.util.spec_from_file_location("p04_qvcache", Path(__file__).parent.parent / "p04-qvcache" / "jobs.py")
QV = importlib.util.module_from_spec(spec)
spec.loader.exec_module(QV)

RUN = QV.RUN
CELL = ("spacev-aker-0.99", 0.01)


def cells(dataset):
    return [c for c in QV.cells(dataset) if c == CELL]


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    return QV.post(dataset, cell, budget, threads)


def expected(dataset, cell, budget):
    return QV.expected(dataset, cell, budget)
