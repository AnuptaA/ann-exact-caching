"""p96-v6-drift-extra: the ReCal runs of p21-drift-extra on LAION under the final-v6 preset: the multishift stream with the none, debt and
hold variants, and the unservable shift with its report. Seed 0, 1%. Untimed. The multishift and unservable streams are already in the
cell's prep (p21-drift-extra), so no prep step runs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import laion_v6 as v6

RUN = "p96-v6-drift-extra"
P21 = v6.load("p21-drift-extra")
P21.RUN = RUN
P12 = P21.P12
P12.RUN = RUN


def cells(dataset):
    return P21.cells(dataset)


def jobs(dataset, cell, budget, threads):
    out = []
    stream = P21.extra_stream(dataset)
    for variant, extra in P21.VARIANTS.items():
        name = P21.run_name(cell, variant)
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=P21.SEED,
                                variant=P12.VARIANT(dataset))
        out.append((name, v6.convert(["preset=final"] + sets + [f"stream={stream}"] + extra)))
    name = P21.unservable_name(cell)
    sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=P21.SEED,
                            variant=P12.VARIANT(dataset))
    out.append((name, v6.convert(["preset=final"] + sets + ["stream=unservable"])))
    return out


def post(dataset, cell, budget, threads):
    prep = f"{common.RES}/online/{cell}"
    out = common.RUNS / RUN / dataset / P21.unservable_name(cell)
    report = (f"PYTHONPATH=. {common.PY} simulations/approximate_hits/unservable_report.py --run {out / 'ogreedy.json'} "
              f"--prep {prep} --out {out / 'report.json'}")
    return [(f"{cell}_unservable_report", report, str(out / "report.json"), [])]


def expected(dataset, cell, budget):
    names = [P21.run_name(cell, v) for v in P21.VARIANTS]
    return [f"{n}/{f}" for n in names for f in ("ogreedy.json", "DONE")] + [
        f"{P21.unservable_name(cell)}/{f}" for f in ("ogreedy.json", "report.json")]
