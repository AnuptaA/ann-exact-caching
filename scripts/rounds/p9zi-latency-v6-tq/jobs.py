"""p9zi-latency-v6-tq: ReCal's timed arms of p01e-latency on TriviaQA under the final-v6 preset (R and max_ball_k from the
search-list rule, abstention restart on): the timed run at 1% and 10%, the memory split at the decision budget (ReCal timed at
phi * b, then the two-arm replay) and the cell's replay (none, the equal-memory node cache, ours). Timed, one step at a time.
Replays time ReCal's arm only (the none and node arms and the baselines' replays do not depend on R and stay from p01e-latency and
p06e-tq-replay); RECAL_V6_FULL_REPLAY=1 adds the none and equal-memory node arms to every replay.
Default (RECAL_V6_MEASURE unset): DiskANN alone, the node-cache points and the node check are p01e-latency's recordings on this
instance (the deep-query latency a miss is charged was measured at R = 100: a deep query reads the same as a normal one, p70-rcost).
RECAL_V6_MEASURE=1: measure them here too. Zipf 0.99 runs the memory split phi 0.5 only, as in p01e-latency."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import tqtimed
import v6wrap

RUN = "p9zi-latency-v6-tq"
OLD_RUN = "p01e-latency"
MEASURE = os.environ.get("RECAL_V6_MEASURE") == "1"
_M = v6wrap.load(OLD_RUN, RUN)
_CHECK_PATH, _POST, _EXPECTED, _PHIS = _M.check_path, _M.post, _M.expected, _M.phis
_ours_step = tqtimed.make_ours_step(_M)
_M.ours_step = _ours_step
FULL_REPLAY = os.environ.get("RECAL_V6_FULL_REPLAY") == "1"
_REPLAY_STEP = _M.replay_step


def replay_step(dataset, name, cell, arms, budget=None, phi=None, node_budgets=()):
    if not FULL_REPLAY:
        arms, node_budgets = [a for a in arms if a != "none"], ()
    return _REPLAY_STEP(dataset, name, cell, arms, budget, phi, node_budgets)


def without_stop_rule(steps):
    return [s for s in steps if not s[0].endswith("_stop_rule")]


def phis(cell=None):
    """The memory splits of a cell: Zipf 0.99 had phi 0.5 only in p01e-latency."""
    if cell is not None and cell.endswith("0.99") and not common.DRY:
        return (0.5,)
    return _PHIS()


def old_root(dataset):
    return common.RUNS / OLD_RUN / dataset


def check_path(dataset, cell):
    return _CHECK_PATH(dataset, cell) if common.DRY or MEASURE else old_root(dataset) / f"{cell}_nodes_check" / "nodes_check.json"


def post(dataset, cell, budget, threads):
    if common.DRY or MEASURE:
        return without_stop_rule(_POST(dataset, cell, budget, threads))
    base_lat = old_root(dataset) / f"{cell}_base" / _M.DEEP_LAT
    missing = [p for p in [base_lat] + [old_root(dataset) / f"{cell}_b{_M.decision(dataset, cell):g}_phi{phi:g}_node" / _M.DEEP_LAT
                                         for phi in phis(cell)] if not p.exists()]
    if missing:
        raise SystemExit(f"p01e-latency recordings missing for {cell}: {[str(p) for p in missing]}")
    steps = [_ours_step(dataset, f"{cell}_b{budget:g}_ours", cell, budget, base_lat, threads, budget)]
    if budget == _M.decision(dataset, cell):
        for phi in phis(cell):
            tag = f"{cell}_b{budget:g}_phi{phi:g}"
            node_lat = old_root(dataset) / f"{tag}_node" / _M.DEEP_LAT
            steps.append(_ours_step(dataset, f"{tag}_ours", cell, round(budget * phi, 8), node_lat, threads, budget))
            ours = _M.root(dataset) / f"{tag}_ours" / "ogreedy.json"
            steps.append(_M.replay_step(dataset, f"{tag}_replay", cell, ["none", f"ours_phi{phi:g}={ours}"], budget, phi))
    if _M.is_last_budget(dataset, cell, budget):
        steps.append(_M.replay_step(dataset, f"{cell}_replay_ours", cell, _M.multi_arms(dataset, cell),
                                    node_budgets=_M.replay_budgets(dataset, cell)))
    return steps


def expected(dataset, cell, budget):
    if common.DRY or MEASURE:
        return [f for f in _EXPECTED(dataset, cell, budget) if "_stop_rule/" not in f]
    files = [f"{cell}_b{budget:g}_ours/{f}" for f in ("ogreedy.json", "DONE")]
    if budget == _M.decision(dataset, cell):
        for phi in phis(cell):
            tag = f"{cell}_b{budget:g}_phi{phi:g}"
            files += [f"{tag}_ours/{f}" for f in ("ogreedy.json", "DONE")]
            files += [f"{tag}_replay/{f}" for f in ("replay.json", "DONE")]
    if _M.is_last_budget(dataset, cell, budget):
        files += [f"{cell}_replay_ours/{f}" for f in ("replay.json", "DONE")]
    return files


_M.check_path, _M.phis, _M.post, _M.expected, _M.replay_step = check_path, phis, post, expected, replay_step
v6wrap.export(_M, globals())
