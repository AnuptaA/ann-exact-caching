"""p95d2-v6-seeds12-030m099: SPACEV Zipf 0.99, 1%, 30M prefix, seeds 1 and 2, abstention restart off, on v13 (diagnostic against the
earlier runs of these seeds). Settings as p51-scale-tuned. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import v6rounds

RUN = "p95d2-v6-seeds12-030m099"
SEEDS = (1, 2)


def keep(cell, budget):
    zipf, n = bs.scale_split(cell)
    return zipf == "0.99" and n == 30_000_000 and budget == 0.01


_src = v6rounds.derive("p51-scale-tuned", RUN, keep=keep)
cells = _src["cells"]
expected = _src["expected"]


def jobs(dataset, cell, budget, threads):
    wanted = {f"{cell}_b{budget:g}_s{s}" for s in SEEDS}
    return [(name, sets + ["abstain_restart=False"]) for name, sets in _src["jobs"](dataset, cell, budget, threads)
            if name in wanted]
