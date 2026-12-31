import glob
import importlib.util
import sys
from pathlib import Path

ROUNDS = Path(__file__).resolve().parents[2] / "scripts" / "rounds"
sys.path.insert(0, str(ROUNDS))

import common  # noqa: E402
import rerun_v14  # noqa: E402


def load(path):
    spec = importlib.util.spec_from_file_location("jobs_" + path.parent.name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_entry_has_one_budget_slot_and_a_new_budget():
    for e in rerun_v14.SPEC.values():
        text = " ".join(e["sets"]) if "sets" in e else e["command"]
        assert text.count("@B@") == 1, e["job"]
        assert float(e["new_budget"]) > 0


def test_new_rounds_build_steps_without_placeholders():
    paths = sorted(Path(p) for p in glob.glob(str(ROUNDS / "u2[0-9][0-9]-v14-*" / "jobs.py")) if int(Path(p).parent.name[1:4]) >= 202)
    assert paths
    for path in paths:
        mod = load(path)
        for ds in ("spacev", "medrag", "laion", "triviaqa"):
            for cell, budget in mod.cells(ds):
                names = []
                for name, sets in mod.jobs(ds, cell, budget, 8):
                    assert not any("@" in s for s in sets)
                    names.append(name)
                for step in mod.post(ds, cell, budget, 16):
                    assert not any(tag in step[1] for tag in ("@B@", "@PY@", "@OUT@")), step[0]
                    names.append(step[0])
                assert len(names) == len(set(names)), path.parent.name
                assert mod.expected(ds, cell, budget)
    assert common.RUNS


def test_replay_step_ours_only_leaves_out_none_and_node_arm(tmp_path):
    import rerun_v14 as rv

    full = rv.replay_step("r", "triviaqa", "c", "0.1", "rec.json", [tmp_path / "x.json"])[1]
    ours = rv.replay_step("r", "triviaqa", "c", "0.1", "rec.json", [tmp_path / "x.json"], ours_only=True)[1]
    assert "--arm none" in full and "--node-budget 0.1" in full
    assert "--arm ours@0.1=rec.json" in ours and "--arm none" not in ours and "--node-budget" not in ours
