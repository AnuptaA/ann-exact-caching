"""Identity rounds of the v14 tag: the sets come from the stored jobs, and the comparison finds a changed leaf."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts" / "rounds"))

import common
import identity_compare as ic
import identity_v14 as iv


def test_sets_keep_the_stored_budget_flags_and_change_only_out():
    for name, e in iv.SPEC.items():
        assert any(s.startswith("budget=") for s in e["sets"]) and "memory-accounting bytes" in e["stored_command"]
        assert common.run_command(e["sets"]).count("--out") == 1, name


def test_compare_ignores_times_and_finds_a_changed_count():
    a = {"args": {"out": "x"}, "git_commit": "1", "log": [{"served": 3, "ex_wall_s": 1.0}],
         "events": [{"event": "ef2_auto", "s": 1.0, "ef2": 5}], "cost": {"calib_s": [0.1]}}
    b = {"args": {"out": "y"}, "git_commit": "2", "log": [{"served": 3, "ex_wall_s": 2.0}],
         "events": [{"event": "ef2_auto", "s": 2.0, "ef2": 5}], "cost": {"calib_s": [0.2]}}
    diffs = []
    ic.walk(a, b, "", diffs)
    assert diffs == []
    b["log"][0]["served"] = 4
    ic.walk(a, b, "", diffs)
    assert diffs == [("/log[0]/served", "3 vs 4")]
