"""p111, p112, p113 and p109: TriviaQA timed reruns on the final-v6 preset."""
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

import common

ROUNDS = ("p9zg-dry-tq-timed", "p9zi-latency-v6-tq", "p9zj-newbudgets-v6-tq", "p9zk-aker-newbudgets-tq")


def load(rnd):
    path = REPO / "scripts" / "rounds" / rnd / "jobs.py"
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def tuned(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "base_sets", common.base_sets)
    monkeypatch.setattr(common, "run_command", common.run_command)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 1250)
    for cell in ("triviaqa-ip-0.6", "triviaqa-ip-0.99"):
        for b in (0.01, 0.1, 0.03, 0.003):
            path = tmp_path / common.tuning_file(cell, b, "f32_m16")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"stage1": {"ef": 32}}))
    return tmp_path


def test_round_files():
    for rnd in ROUNDS:
        assert (REPO / "scripts/rounds" / rnd / "BRANCH").read_text().strip() == "recal"
        for inst in ("triviaqa", "triviaqa2"):
            assert (REPO / "scripts/rounds" / rnd / f"{inst}.sh").exists()


def test_cells_are_split_by_machine():
    for rnd in ("p9zi-latency-v6-tq", "p9zj-newbudgets-v6-tq", "p9zk-aker-newbudgets-tq"):
        one = (REPO / "scripts/rounds" / rnd / "triviaqa.sh").read_text()
        two = (REPO / "scripts/rounds" / rnd / "triviaqa2.sh").read_text()
        assert "triviaqa-ip-0.6:" in one and "triviaqa-ip-0.99" not in one
        assert "triviaqa-ip-0.99:" in two and "triviaqa-ip-0.6" not in two
        assert "RECAL_S3_LABEL=triviaqa2" in two


@pytest.mark.real_tuning
@pytest.mark.parametrize("rnd", ("p9zi-latency-v6-tq", "p9zj-newbudgets-v6-tq"))
def test_timed_ours_steps_use_the_rule(tuned, rnd):
    mod = load(rnd)
    assert mod.RUN == rnd
    steps = []
    for cell, budget in mod.cells("triviaqa"):
        steps += mod.post("triviaqa", cell, budget, 4)
    ours = [s for s in steps if s[0].endswith("_ours") and "online_sim" in s[1]]
    assert ours
    for name, command, marker, deps in ours:
        assert rnd in command
        assert "--abstain-restart" in command
        assert "--R 250" in command and "--max-ball-k 200" in command
        assert "--R 100" not in command


def test_host_rounds_sort_after_the_other_forks_rounds():
    names = sorted(p.name for p in (REPO / "scripts/rounds").glob("p9z*"))
    assert names
    assert all(n > "p99b-replay-v6" and n > "p98zg-drift-extra-v6" for n in names)
    assert all(n > "p97-drift-extra-v6" for n in names)
