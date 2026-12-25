"""p77a-dry-labelcheck and p77e-label-check."""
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


def load():
    path = REPO / "scripts" / "rounds" / "p77e-label-check" / "jobs.py"
    spec = importlib.util.spec_from_file_location("p77_jobs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_round_files():
    for rnd in ("p77a-dry-labelcheck", "p77e-label-check"):
        d = REPO / "scripts" / "rounds" / rnd
        assert (d / "BRANCH").read_text().strip() == "recal"
        assert (d / "spacev.sh").exists()
    assert 'ROUNDS="p77e-label-check"' in (REPO / "scripts/rounds/p77a-dry-labelcheck/spacev.sh").read_text()


def test_every_prefix_and_zipf_once():
    mod = load()
    cells = mod.cells("spacev")
    assert len(cells) == len({c for c, _ in cells}) == 10
    assert any(c.endswith("n100000000") for c, _ in cells) and any(c.endswith("n30000000") for c, _ in cells)
    assert mod.cells("laion") == []


def test_dry_uses_one_cell_and_its_own_result_file(monkeypatch):
    mod = load()
    monkeypatch.setattr(common, "DRY", True)
    assert len(mod.cells("spacev")) == 1
    monkeypatch.setattr(common, "dry_tag", lambda: "_dry77a")
    assert "label_check_dry77a" in mod.result_file("spacev-aker-0.6-n1000000")


def test_post_step_runs_the_check_and_keeps_its_file():
    mod = load()
    (name, cmd, marker, keep), = mod.post("spacev", "spacev-aker-0.6-n1000000", 0.01, 4)
    assert "label_check.py spacev-aker-0.6-n1000000 " in cmd and marker == keep[0] and marker in cmd


def load_collect():
    path = REPO / "scripts" / "rounds" / "p80b-collect-baselines" / "jobs.py"
    spec = importlib.util.spec_from_file_location("p80b_jobs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_collect_round_files_and_cells():
    for rnd in ("p77c-dry-collect", "p80b-collect-baselines"):
        d = REPO / "scripts" / "rounds" / rnd
        assert (d / "BRANCH").read_text().strip() == "recal"
        assert (d / "spacev.sh").exists()
    assert 'ROUNDS="p80b-collect-baselines"' in (REPO / "scripts/rounds/p77c-dry-collect/spacev.sh").read_text()
    mod = load_collect()
    assert len(mod.cells("spacev")) == 20 and mod.cells("laion") == []


def test_collect_dry_reads_the_real_tuning_results(monkeypatch):
    mod = load_collect()
    monkeypatch.setattr(common, "dry_tag", lambda: "_dry77c")
    (name, cmd, marker, keep), = mod.post("spacev", "spacev-aker-0.6-n1000000", 0.01, 4)
    assert "_dry77c" not in cmd.split("collect_tuned.py ")[1].rsplit(" ", 1)[0]
    assert cmd.endswith(marker.rsplit("/", 1)[0]) and "collect_baselines_dry77c" in marker
    assert marker in keep or marker.endswith("stream_stats.json")
