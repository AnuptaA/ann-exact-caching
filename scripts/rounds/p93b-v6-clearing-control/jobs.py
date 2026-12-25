"""p93b-v6-clearing-control: SPACEV Zipf 0.99, 1%, 30M prefix, seed 0, a second run with the abstention restart off (control for the pair of p93a),
everything else identical (final-v6 on v13, where runs are deterministic). Settings as p51-scale-tuned. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import v6rounds

RUN = "p93b-v6-clearing-control"
MODES = {"off2": ["abstain_restart=False"]}


def keep(cell, budget):
    zipf, n = bs.scale_split(cell)
    return zipf == "0.99" and n == 30_000_000 and budget == 0.01


_src = v6rounds.derive("p51-scale-tuned", RUN, keep=keep)
cells = _src["cells"]


def _name(cell, budget, mode):
    return f"{cell}_b{budget:g}_s0_{mode}"


def jobs(dataset, cell, budget, threads):
    out = []
    for name, sets in _src["jobs"](dataset, cell, budget, threads):
        if name != f"{cell}_b{budget:g}_s0":
            continue
        for mode, extra in MODES.items():
            new = _name(cell, budget, mode)
            out.append((new, [s.replace(f"/{name}", f"/{new}") for s in sets] + extra))
    return out


def expected(dataset, cell, budget):
    return [f.replace("_s0/", f"_s0_{mode}/") for f in _src["expected"](dataset, cell, budget) for mode in MODES
            if "_s0/" in f]
