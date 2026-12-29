"""scale-cache-tune: cold-start state and tuned search list core_ef1 of every chosen scaling cell, DiskANN labels, as
e01-tune-budgets does at 10M."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import scale_cache_common as sc

E01 = sc.load("e01-tune-budgets")
RUN = "scale-cache-tune"
cells = sc.cells


def jobs(dataset, cell, budget, threads):
    if E01.tuned(dataset, cell, budget):
        return []
    name, m, pool = E01.final_variant(dataset)
    job = f"state_{cell}_b{budget:g}_{name}"
    sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / job, E01.TUNE.COLD_START_QUERIES, threads,
                            design_ef1=True)
    sets += E01.TUNE.accounting_sets(m, pool) + [f"save_state={common.state_file(cell, budget, name)}"]
    return [(job, sets)]


post = E01.post
