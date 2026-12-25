"""p98zcq-nondet-seq: p98zcn-nondet with CORE_SEQ_BUILD=1 (sequential graph builds). The compaction rebuild_index(32) builds the cache
graph with 32 threads, which makes the graph (and later features) differ between runs; p98zcn-nondet's runs first differed at batch 50.
Same MedRAG cell, two runs at the default threads and one at core_threads=1, PYTHONHASHSEED=0, --fingerprint. Untimed. Instance: medrag."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import v6wrap

RUN = "p98zcq-nondet-seq"
_M = v6wrap.load("p02-headline", RUN)
CELL = ("medrag-ip-100k", 0.001)
ARMS = [("def_a", None), ("def_b", None), ("thr1_a", 1)]


def cells(dataset):
    return [CELL] if dataset == "medrag" else []


def name_of(cell, budget, arm):
    return f"{cell}_b{budget:g}_{arm}_s0"


def jobs(dataset, cell, budget, threads):
    out = []
    for arm, thr in ARMS:
        name = name_of(cell, budget, arm)
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, thr or threads, seed=0,
                                variant=_M.DEEP.variant(dataset))
        out.append((name, v6wrap.to_v6(["preset=final"] + sets) + ["fingerprint=True"]))
    return out


def expected(dataset, cell, budget):
    return [str(common.RUNS / RUN / dataset / name_of(cell, budget, arm) / "ogreedy.json") for arm, _ in ARMS]
