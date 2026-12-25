"""p89a-dry-tqv6, p90-ef1-newbudgets-tq, p91-headline-v6: TriviaQA headline hit rates on the final-v6 preset."""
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
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 1250)
    for cell in ("triviaqa-ip-0.6", "triviaqa-ip-0.99"):
        for b in (0.01, 0.1, 0.03, 0.003):
            path = tmp_path / common.tuning_file(cell, b, "f32_m16")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"stage1": {"ef": 32}}))
    return tmp_path


def test_round_files():
    for rnd in ("p89a-dry-tqv6", "p90-ef1-newbudgets-tq", "p91-headline-v6"):
        assert (REPO / "scripts/rounds" / rnd / "BRANCH").read_text().strip() == "recal"
        assert (REPO / "scripts/rounds" / rnd / "triviaqa.sh").exists()
    dry = (REPO / "scripts/rounds/p89a-dry-tqv6/triviaqa.sh").read_text()
    assert "p90-ef1-newbudgets-tq p91-headline-v6" in dry


@pytest.mark.real_tuning
def test_headline_runs_use_the_rule_and_the_new_preset(tuned):
    mod = load("p91-headline-v6")
    assert [b for c, b in mod.cells("triviaqa") if c == "triviaqa-ip-0.6"] == [0.01, 0.1, 0.03, 0.003]
    jobs = [j for cell, b in mod.cells("triviaqa") for j in mod.jobs("triviaqa", cell, b, 4)]
    assert len(jobs) == 2 * 4 * 3
    for name, sets in jobs:
        assert sets[0] == "preset=final-v6" and "preset=final" not in sets
        assert "R=250" in sets and "max_ball_k=200" in sets
        assert any(s.startswith("backend_file=") for s in sets)
    assert {n.rsplit("_s", 1)[1] for n, _ in jobs} == {"0", "1", "2"}


def test_ef1_round_shares_the_p60_jobs():
    mod = load("p90-ef1-newbudgets-tq")
    assert mod.RUN == "p90-ef1-newbudgets-tq"
    assert [b for c, b in mod.cells("triviaqa")][:2] == [0.03, 0.03]


@pytest.mark.real_tuning
def test_v13_headline_round_matches_p91_under_a_new_name(tuned):
    new = load("p9zle-headline-v13-tq")
    old = load("p91-headline-v6")
    assert new.RUN == "p9zle-headline-v13-tq" and "p9zle-headline-v13-tq" > "p9zld-tq-qv-triviaqa2"
    assert new.cells("triviaqa") == old.cells("triviaqa")
    assert (REPO / "scripts/rounds/p9zle-headline-v13-tq/triviaqa.sh").exists()
    jobs = [j for cell, b in new.cells("triviaqa") for j in new.jobs("triviaqa", cell, b, 4)]
    assert len(jobs) == 24
    assert all(sets[0] == "preset=final-v6" for _, sets in jobs)
