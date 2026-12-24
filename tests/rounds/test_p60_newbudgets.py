"""p60-p65: the 0.3% and 3% budgets of the SPACEV and TriviaQA cells (hit rate, single-client latency, tuned baselines)."""
import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent.parent
os.environ["RECAL_REPO"] = str(REPO)

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")
sys.path.insert(0, str(REPO / "scripts" / "rounds"))

import common

ROUNDS = ("p60-ef1-newbudgets", "p61-headline-newbudgets", "p62-aker-newbudgets", "p63-latency-newbudgets", "p64-qvcache-newbudgets",
          "p65-tq-qv-timed")


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), REPO / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def names(steps):
    return [s[0] for s in steps]


def test_round_files():
    for rnd in ROUNDS:
        assert (REPO / "scripts" / "rounds" / rnd / "BRANCH").read_text().strip() == "recal"
    for rnd in ROUNDS[:4]:
        for inst in ("spacev", "triviaqa"):
            assert (REPO / "scripts" / "rounds" / rnd / f"{inst}.sh").exists()
    for inst in ("spacev", "laion", "medrag", "triviaqa2"):
        assert (REPO / "scripts" / "rounds" / "p64-qvcache-newbudgets" / f"{inst}.sh").exists()
    assert (REPO / "scripts" / "rounds" / "p65-tq-qv-timed" / "triviaqa.sh").exists()


def test_cells_are_the_four_pairs_at_each_new_budget():
    for rnd in ROUNDS:
        mod = load(rnd)
        spacev = mod.cells("spacev")
        assert spacev[0] == ("spacev-aker-0.6", 0.03)
        assert sorted(b for _, b in spacev) == [0.003, 0.003, 0.03, 0.03]
        assert {c for c, _ in mod.cells("triviaqa")} == {"triviaqa-ip-0.6", "triviaqa-ip-0.99"}
        assert mod.cells("laion") == []


def test_peer_scripts_split_the_triviaqa_cells_without_overlap():
    root = REPO / "scripts" / "rounds" / "p64-qvcache-newbudgets"
    chosen = []
    for inst in ("laion", "medrag", "triviaqa2"):
        text = (root / f"{inst}.sh").read_text()
        assert "RECAL_STEPS=untimed" in text and "RECAL_S3_LABEL=" in text
        chosen += next(line for line in text.splitlines() if "RECAL_CELLS=" in line).split("RECAL_CELLS=")[1].split()[0].split(",")
    want = [f"{c}:{b:g}" for c, b in load("p64-qvcache-newbudgets").cells("triviaqa")]
    assert sorted(chosen) == sorted(want)


def test_headline_is_one_seed_under_its_own_name():
    mod = load("p61-headline-newbudgets")
    for cell, budget in mod.cells("triviaqa"):
        (name, sets), = mod.jobs("triviaqa", cell, budget, 8)
        assert name == f"{cell}_b{budget:g}_s0"
        assert f"budget={budget:g}" in sets
        assert mod.expected("triviaqa", cell, budget)[0].startswith(f"{cell}_b{budget:g}_s0/")


def test_tuning_round_uses_its_own_folder():
    mod = load("p60-ef1-newbudgets")
    assert mod.E01.RUN == "p60-ef1-newbudgets"
    assert mod.post.__module__ == mod.E01.post.__module__


def test_aker_has_no_variants_and_its_own_outputs():
    mod = load("p62-aker-newbudgets")
    steps = mod.post("spacev", "spacev-aker-0.6", 0.003, 8)
    got = names(steps)
    assert "spacev-aker-0.6_b0.003_tune" in got and "spacev-aker-0.6_b0.003_select" in got
    assert not any("_T" in n or "_k" in n or "vectoronly" in n for n in got)
    assert all("p62-aker-newbudgets" in out for out in mod.expected("spacev", "spacev-aker-0.6", 0.003) if "/runs/" in out)


def test_latency_steps_charge_the_p01e_base_latency():
    mod = load("p63-latency-newbudgets")
    cell, budget = "triviaqa-ip-0.99", 0.03
    check, node, ours = mod.post("triviaqa", cell, budget, 8)
    assert check[0] == f"{cell}_nodes_check" and "--phi" not in check[1]
    assert node[0] == f"{cell}_b0.03_node" and "--phi 0.0" in node[1]
    assert "p01e-latency/triviaqa/triviaqa-ip-0.99_base/backend_deep_lat.npy" in ours[1]
    assert "p63-latency-newbudgets" in ours[2]
    assert mod.STOP_ON_FAILURE


def test_qvcache_cell_steps_run_at_a_third_of_a_percent():
    mod = load("p64-qvcache-newbudgets")
    got = names(mod.post("spacev", "spacev-aker-0.99", 0.003, 8))
    assert "spacev-aker-0.99_b0.003_cell" in got and "spacev-aker-0.99_b0.003_final" in got


def test_qvcache_steps_at_three_percent_skip_the_untuned_line():
    mod = load("p64-qvcache-newbudgets")
    got = names(mod.post("spacev", "spacev-aker-0.6", 0.03, 8))
    assert "spacev-aker-0.6_b0.03_final" in got and "spacev-aker-0.6_b0.03_timed" in got
    assert not any(n.endswith("_untuned") for n in got)
    assert all(not p.endswith("untuned.json") for p in mod.expected("spacev", "spacev-aker-0.6", 0.03))
    untimed = [n for n in got if not common.is_timed_step(n)]
    assert "spacev-aker-0.6_b0.03_timed" not in untimed


def test_timed_round_reads_the_peers_of_p64():
    mod = load("p65-tq-qv-timed")
    steps = mod.post("triviaqa", "triviaqa-ip-0.6", 0.03, 8)
    fetch = next(s for s in steps if s[0].endswith("_timed_peerfetch"))
    assert "RECAL_PEER_ROUND=p64-qvcache-newbudgets" in fetch[1] and "fetch-qv triviaqa-ip-0.6 0.03" in fetch[1]
    assert steps[-1][0] == "triviaqa-ip-0.6_b0.03_timed"


def test_dry_latency_run_measures_its_own_base(monkeypatch):
    mod = load("p63-latency-newbudgets")
    monkeypatch.setattr(common, "DRY", True)
    steps = mod.post("spacev", "spacev-aker-0.6", 0.03, 8)
    assert names(steps)[1] == "spacev-aker-0.6_base"
    assert "p63-latency-newbudgets/spacev/spacev-aker-0.6_base/backend_deep_lat.npy" in steps[-1][1]


def test_qvtimed_upload_copies_timed_recordings_to_the_table_folder():
    mod = load("p66-qvtimed-upload")
    (step,) = mod.post("spacev", "spacev-aker-0.99", 0.03, 8)
    assert step[0] == "spacev-aker-0.99_b0.03_qvtimed_upload"
    assert "qvcache-timed/spacev/spacev-aker-0.99_b0.03/" in step[1] and "--include 'timed_*.json'" in step[1]
    assert step[2].endswith("/UPLOADED")
