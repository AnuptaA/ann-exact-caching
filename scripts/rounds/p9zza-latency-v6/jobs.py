"""p9zza-latency-v6: ReCal's timed arms of p01e-latency under the final-v6 preset (R and max_ball_k from the search-list rule,
abstention restart on): the timed run at every budget, the memory split at the decision budget (ReCal timed at phi * b, then the
two-arm replay), and the cell's replay (none, the equal-memory node cache, ours at the replay budgets). DiskANN alone, the node
cache points and the node check are the recordings of p01e-latency; they are read from there (the deep-query latency a miss is
charged is the one measured at R = 100: a deep query with k <= L reads the same as a normal one, p70-rcost). A dry run measures
them itself, as p01e-latency does. Timed: one step at a time on an idle instance, MedRAG only (the first cell and budget)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import v6wrap

RUN = "p9zza-latency-v6"
OLD_RUN = "p01e-latency"
_M = v6wrap.load(OLD_RUN, RUN)
_CHECK_PATH, _POST, _EXPECTED = _M.check_path, _M.post, _M.expected


def old_root(dataset):
    return common.RUNS / OLD_RUN / dataset


def check_path(dataset, cell):
    return _CHECK_PATH(dataset, cell) if common.DRY else old_root(dataset) / f"{cell}_nodes_check" / "nodes_check.json"


def ours_step(dataset, name, cell, budget_run, lat_file, threads, tune_budget):
    """p01e-latency's timed ReCal step, with R and max_ball_k from the preset (the rule) instead of 100 and 50."""
    run_dir = _M.root(dataset) / name
    sets = common.base_sets(cell, tune_budget, run_dir, None, len(common.block_cores("recal")), seed=0,
                            variant=_M.DEEP.variant(dataset))
    sets = [f"budget={budget_run:g}" if s.startswith("budget=") else s for s in sets]
    sets += [f"timing_compose={lat_file}", f"timing_compose_every={_M.compose_every()}", f"timing_every={_M.TIMING_EVERY}",
             "log_served=True"]
    return (name, common.pin_command(common.run_command([f"preset={common.PRESET}"] + sets), "recal"),
            str(run_dir / "ogreedy.json"), [])


def post(dataset, cell, budget, threads):
    if common.DRY:
        return _POST(dataset, cell, budget, threads)
    base_lat = old_root(dataset) / f"{cell}_base" / _M.DEEP_LAT
    steps = [ours_step(dataset, f"{cell}_b{budget:g}_ours", cell, budget, base_lat, threads, budget)]
    if budget == _M.decision(dataset, cell):
        for phi in _M.phis():
            tag = f"{cell}_b{budget:g}_phi{phi:g}"
            node_lat = old_root(dataset) / f"{tag}_node" / _M.DEEP_LAT
            steps.append(ours_step(dataset, f"{tag}_ours", cell, round(budget * phi, 8), node_lat, threads, budget))
            ours = _M.root(dataset) / f"{tag}_ours" / "ogreedy.json"
            steps.append(_M.replay_step(dataset, f"{tag}_replay", cell, ["none", f"ours_phi{phi:g}={ours}"], budget, phi))
    if _M.is_last_budget(dataset, cell, budget):
        steps.append(_M.replay_step(dataset, f"{cell}_replay_ours", cell, _M.multi_arms(dataset, cell),
                                    node_budgets=_M.replay_budgets(dataset, cell)))
    return steps


def expected(dataset, cell, budget):
    if common.DRY:
        return _EXPECTED(dataset, cell, budget)
    files = [f"{cell}_b{budget:g}_ours/{f}" for f in ("ogreedy.json", "DONE")]
    if budget == _M.decision(dataset, cell):
        for phi in _M.phis():
            tag = f"{cell}_b{budget:g}_phi{phi:g}"
            files += [f"{tag}_ours/{f}" for f in ("ogreedy.json", "DONE")]
            files += [f"{tag}_replay/{f}" for f in ("replay.json", "DONE")]
    if _M.is_last_budget(dataset, cell, budget):
        files += [f"{cell}_replay_ours/{f}" for f in ("replay.json", "DONE")]
    return files


_M.check_path, _M.ours_step, _M.post, _M.expected = check_path, ours_step, post, expected
v6wrap.export(_M, globals())
