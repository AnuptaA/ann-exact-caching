"""p50-scale-tune and p51-scale-tuned: per-prefix search list tuning and the tuned scaling runs."""
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent.parent
os.environ["RECAL_REPO"] = str(REPO)

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")
sys.path.insert(0, str(REPO / "scripts" / "rounds"))

import baseline_settings as bs
import common


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), REPO / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ef1_of(sets):
    return next(s for s in sets if s.startswith("core_ef1="))


@pytest.fixture
def tuned_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO", tmp_path)
    for cell, budget in bs.scale_cells() + [(bs.scale_parent(c), b) for c, b in bs.scale_cells()]:
        path = tmp_path / common.tuning_file(cell, budget, "native_m16")
        path.parent.mkdir(parents=True, exist_ok=True)
        n = bs.scale_split(cell)[1] if "-n" in cell else 10_000_000
        path.write_text(json.dumps({"stage1": {"ef": 16 if n < 30_000_000 else 128}}))
    return tmp_path


def test_round_files():
    for rnd in ("p49-dry-scale", "p50-scale-tune", "p51-scale-tuned"):
        d = REPO / "scripts" / "rounds" / rnd
        assert (d / "BRANCH").read_text().strip() == "recal"
        assert (d / "spacev.sh").exists()
    assert "p50-scale-tune p51-scale-tuned" in (REPO / "scripts/rounds/p49-dry-scale/spacev.sh").read_text()


def test_tune_covers_every_prefix_but_10m():
    mod = load("p50-scale-tune")
    cells = mod.cells("spacev")
    assert len(cells) == 16 and all(not c.endswith("n10000000") for c, _ in cells)
    assert mod.cells("laion") == []
    assert all(b < 1.0 for _, b in cells)


def test_tune_state_job_and_tuning_step_agree_on_files():
    mod = load("p50-scale-tune")
    cell, budget = "spacev-aker-0.99-n100000000", 0.01
    (name, sets), = mod.jobs("spacev", cell, budget, 8)
    state = common.state_file(cell, budget, "native_m16")
    assert f"save_state={state}" in sets and "core_shell_code=sq" in sets
    assert not any(s.startswith("backend_file=") for s in sets)
    (step, cmd, marker, keep), = mod.post("spacev", cell, budget, 8)
    assert f"--state {state}" in cmd and "--graph-m 16" in cmd and f"--out {marker}" in cmd
    assert marker == common.tuning_file(cell, budget, "native_m16") and keep == [marker]


@pytest.mark.real_tuning
def test_tuned_runs_use_each_prefix_own_search_list(tuned_repo):
    mod = load("p51-scale-tuned")
    ef = {}
    for cell, budget in mod.cells("spacev"):
        for name, sets in mod.jobs("spacev", cell, budget, 8):
            ef[(cell, budget, name)] = ef1_of(sets)
    assert ef[("spacev-aker-0.6-n3000000", 0.01, "spacev-aker-0.6-n3000000_b0.01_s2")] == "core_ef1=16"
    assert ef[("spacev-aker-0.6-n100000000", 0.1, "spacev-aker-0.6-n100000000_b0.1_s1")] == "core_ef1=128"


@pytest.mark.real_tuning
def test_10m_cells_keep_seed_0_and_own_tuning(tuned_repo):
    mod = load("p51-scale-tuned")
    cell = "spacev-aker-0.99-n10000000"
    names = [n for n, _ in mod.jobs("spacev", cell, 0.01, 8)]
    assert names == [f"{cell}_b0.01_s1", f"{cell}_b0.01_s2"]
    other = "spacev-aker-0.6-n30000000"
    assert len(mod.jobs("spacev", other, 0.1, 8)) == 3
    total = sum(len(mod.jobs("spacev", c, b, 8)) for c, b in mod.cells("spacev"))
    assert total == 16 * 3 + 4 * 2


@pytest.mark.real_tuning
def test_tuned_runs_fail_without_a_tuning_file(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO", tmp_path)
    mod = load("p51-scale-tuned")
    with pytest.raises(SystemExit):
        mod.jobs("spacev", "spacev-aker-0.6-n1000000", 0.01, 8)


def test_tune_core_labels_fall_back_to_the_exact_top_k():
    text = (REPO / "simulations/approximate_hits/tune_core.py").read_text()
    assert "w.answers_file.exists()" in text and "top[:, :int(st[\"k\"])]" in text


def test_names_sort_in_order():
    assert "p40-qv-replay-10pct" < "p49-dry-scale" < "p50-scale-tune" < "p51-scale-tuned"
