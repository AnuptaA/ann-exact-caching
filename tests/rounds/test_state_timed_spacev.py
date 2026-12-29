import importlib.util
import re
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


def load(name, tag):
    spec = importlib.util.spec_from_file_location(tag, ROUNDS / name / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_spacev_timed_steps(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 512)
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    new = load("u146-recal-state-timed-spacev", "u146_t")
    steps = {s[0]: s for s in new.post("spacev", "spacev-aker-0.6", 0.01, 8)}
    names = list(steps)
    assert names[:2] == ["spacev-aker-0.6_base_ref", "spacev-aker-0.6_reference"]
    assert len([n for n in names if n.endswith("_ours") and "replay" not in n]) == 3 + 2 + 2 + 3
    assert [n for n in names if "replay" in n] == ["spacev-aker-0.6_replay_ours", "spacev-aker-0.99_replay_ours"]
    old6 = load("p99zzs1-v6-spacev-latency", "p1_t")
    base = old6.old_root("spacev") / "spacev-aker-0.6_base" / old6.P01.DEEP_LAT
    ref = old6.ours_step("spacev", "spacev-aker-0.6_b0.01_ours", "spacev-aker-0.6", 0.01, base, 0.01)
    got, want = steps["spacev-aker-0.6_b0.01_ours"][1].split(), ref[1].split()
    assert len(got) == len(want)
    other = [(a, b) for a, b in zip(got, want) if a != b and "u146" not in a]
    assert [a for a, _ in other] == ["0.00752961"]
    for name, step in steps.items():
        if "_phi" in name:
            assert "_node/backend_deep_lat.npy" in step[1] and "timing_compose" in step[1] or "timing-compose" in step[1]
    budget = float(re.search(r"--budget (\S+)", steps["spacev-aker-0.99_b0.01_phi0.25_ours"][1]).group(1))
    assert budget == pytest.approx(0.000720142, abs=1e-8)
