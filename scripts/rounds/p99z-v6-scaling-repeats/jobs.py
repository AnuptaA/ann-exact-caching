"""p99z-v6-scaling-repeats: SPACEV Zipf 0.6, 1%, 100M prefix under final-v6 (abstention restart on), seeds 0 and 1, three
repeats each, to measure run-to-run spread. Same settings as p99-v6-scaling. Untimed, hours long; runs after the other reruns."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import v6rounds

RUN = "p99z-v6-scaling-repeats"
SEEDS = (0, 1)
REPEATS = (1, 2, 3)


def keep(cell, budget):
    zipf, n = bs.scale_split(cell)
    return zipf == "0.6" and n == 100_000_000 and budget == 0.01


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
