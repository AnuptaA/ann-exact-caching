"""p95-v6-drift: the ReCal runs of p12-drift on LAION (abrupt shift) under the final-v6 preset: the oracle lines of the two phases and the
none and debt variants, seed 0, 1%. Untimed. The baselines and the QVCache step of p12-drift stay as they are."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import laion_v6 as v6

RUN = "p95-v6-drift"
P12 = v6.load("p12-drift")
P12.RUN = RUN


def cells(dataset):
    return P12.cells(dataset)


def jobs(dataset, cell, budget, threads):
    out = []
    for phase in ("A", "B"):
        name = f"{cell}_oracle{phase}_s0"
        sets = P12.base(dataset, cell, budget, name, threads, 0) + [f"stream=shift{phase}", f"warmup={P12.ORACLE_WARMUP}"]
        out.append((name, v6.convert(["preset=final"] + sets)))
    stream = P12.stream_of(cell)
    for variant, extra in P12.VARIANTS.items():
        name = P12.timed_name(cell, f"drift_{variant}", dataset)
        sets = P12.base(dataset, cell, budget, name, threads, 0) + ["log_served=True", f"stream={stream}"] + extra
        out.append((name, v6.convert(["preset=final"] + sets)))
    return out


def expected(dataset, cell, budget):
    names = [f"{cell}_oracle{p}_s0" for p in "AB"] + [P12.timed_name(cell, f"drift_{v}", dataset) for v in P12.VARIANTS]
    return [f"{n}/{f}" for n in names for f in ("ogreedy.json", "DONE")]
