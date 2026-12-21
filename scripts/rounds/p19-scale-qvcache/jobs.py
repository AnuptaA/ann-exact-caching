"""p19-scale-qvcache: QVCache on the scaling prefixes (Phase 8): the p04-qvcache pipeline (tuning grid on a prefix of the stream,
refinement, full stream) per prefix and cache size at T = 0.9; no timed runs and no untuned arm. Exact top-500 labels as the reference design's Fig. 23.
Needs Docker, the preps of p16-scale-prep and the QVCache build of p04-qvcache (rebuilt here when missing).
Tuned settings: baseline_settings.tuned_path("qvcache", cell, budget)."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs

RUN = "p19-scale-qvcache"


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


QV = _module("p04-qvcache")


def cells(dataset):
    return bs.scale_cells() if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    steps = [QV.post_build()] + QV.pipeline(dataset, cell, budget, 10)
    steps = [(n, f"{c} && touch {m}" if n.endswith(("_tune", "_refine")) else c, m, keep) for n, c, m, keep in steps]
    tuned = str(bs.tuned_path("qvcache", cell, budget))
    steps.append((f"{cell}_b{budget:g}_tuned", f"{QV.SETTINGS} tuned-qv {cell} {budget:g} 0.9 10", tuned, [tuned]))
    return steps


def expected(dataset, cell, budget):
    return [str(bs.qv_cell_dir(cell, budget) / "final.json"), str(bs.tuned_path("qvcache", cell, budget))]
