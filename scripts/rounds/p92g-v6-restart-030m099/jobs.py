"""p92g-v6-restart-030m099: SPACEV Zipf 0.99, 1%, 30M prefix under final-v6 (abstention restart on), seed 0, three runs, same
settings as p51-scale-tuned. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import v6rounds

RUN = "p92g-v6-restart-030m099"
SEEDS = (0,)
REPEATS = (1, 2, 3)


def keep(cell, budget):
    zipf, n = bs.scale_split(cell)
    return zipf == "0.99" and n == 30_000_000 and budget == 0.01


_src = v6rounds.derive("p51-scale-tuned", RUN, keep=keep)
cells = _src["cells"]


def _tag(cell, budget, seed, rep):
    return f"{cell}_b{budget:g}_s{seed}", f"{cell}_b{budget:g}_s{seed}_r{rep}"


def jobs(dataset, cell, budget, threads):
    out = []
    for name, sets in _src["jobs"](dataset, cell, budget, threads):
        for seed in SEEDS:
            old, _ = _tag(cell, budget, seed, 0)
            if name != old:
                continue
            for rep in REPEATS:
                _, new = _tag(cell, budget, seed, rep)
                out.append((new, [s.replace(f"/{old}", f"/{new}") for s in sets]))
    return out


def expected(dataset, cell, budget):
    return [f.replace(f"_s{seed}/", f"_s{seed}_r{rep}/") for f in _src["expected"](dataset, cell, budget)
            for seed in SEEDS for rep in REPEATS if f"_s{seed}/" in f]
