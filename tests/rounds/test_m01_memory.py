"""m01-memory: step lists, dry trimming, the options the measurement adds, and the report's table and proposals."""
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
sys.path.insert(0, str(REPO))

import common
from simulations.approximate_hits import mem_probe

ROUND = REPO / "scripts" / "rounds" / "m01-memory"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


JOBS = load("m01_jobs", ROUND / "jobs.py")
REPORT = load("m01_report", ROUND / "report.py")


def test_round_files_and_cells():
    assert (ROUND / "BRANCH").read_text().strip() == "recal"
    for ds in ("spacev", "triviaqa", "laion", "medrag"):
        assert f"run.py m01-memory {ds}" in (ROUND / f"{ds}.sh").read_text()
    assert JOBS.cells("spacev") == [("spacev-aker-0.6", 0.01)]
    assert JOBS.cells("laion") == [("rc-diffusiondb", 0.01)]
    assert JOBS.cells("triviaqa") == [] and JOBS.cells("medrag") == []


def test_steps_cover_every_system_and_expected_files():
    cell, budget = JOBS.cells("spacev")[0]
    steps = JOBS.post("spacev", cell, budget, 8)
    names = [s[0] for s in steps]
    assert names[:2] == ["build_aker", "build_qvcache"] and names[-1] == f"{cell}_report"
    for system in ("recal", "aker", "prox", "qvcell", "qvcache"):
        assert f"{cell}_{system}" in names
    assert len(set(names)) == len(names)
    cmds = {s[0]: s[1] for s in steps}
    assert "--mem-report" in cmds[f"{cell}_recal"] or "mem_report" in cmds[f"{cell}_recal"]
    assert "libakershim_init.so" in cmds[f"{cell}_aker"] and "aker_prox" in cmds[f"{cell}_prox"] and "--prox-frac" in cmds[f"{cell}_prox"]
    assert "qv_mem.py" in cmds[f"{cell}_qvcache"]
    expected = JOBS.expected("spacev", cell, budget)
    for step in ("recal", "aker", "prox", "qvcache", "report"):
        assert any(e.startswith(f"{cell}_{step}/") for e in expected)


def test_dry_run_keeps_one_step_of_each_kind(monkeypatch):
    monkeypatch.setattr(common, "DRY", True)
    cell, budget = JOBS.cells("laion")[0]
    steps = JOBS.post("laion", cell, budget, 8)
    kinds = [common.job_kind(cell, s[0]) for s in steps]
    assert len(set(kinds)) == len(kinds)
    assert "--max-requests" in {s[0]: s[1] for s in steps}[f"{cell}_aker"]


def test_online_sim_takes_mem_report():
    cmd = common.run_command(["preset=final", "mem_report=/tmp/x/mem.json"])
    assert "--mem-report /tmp/x/mem.json" in cmd
    assert "--mem-report" not in common.run_command(["preset=final"])


def test_snapshot_appends(tmp_path):
    path = tmp_path / "m.json"
    mem_probe.snapshot(path, "a", x=1)
    mem_probe.snapshot(path, "b")
    snaps = json.loads(path.read_text())
    assert [s["label"] for s in snaps] == ["a", "b"] and snaps[0]["x"] == 1


def snap(label, anon_mb, **extra):
    return dict(label=label, anon_kb=int(anon_mb * 1e6 / 1024), **extra)


def test_report_flags_and_implied_coordinate(tmp_path):
    n_db, d, coord, k = 10_000_000, 100, 1, 10
    slots = 59_000
    float32_slot = 48 + 4 * d + (80 + 4 * d + 32) / k
    run = tmp_path / "run"
    cell = "c"
    (run / f"{cell}_aker").mkdir(parents=True)
    (run / f"{cell}_aker" / "mem_aker.json").write_text(json.dumps([
        snap("before_create", 1000, pool_slots=slots), snap("after_create", 1000),
        snap("warmup_end", 1000 + slots * float32_slot * 0.4 / 1e6, status="x"),
        snap("end", 1000 + slots * float32_slot / 1e6, status="Pool: 59000 / 59000", library_mb=30.0)]))
    (run / f"{cell}_qvcache").mkdir()
    cap = 28_000
    point = coord * d + 4 + 4 * 64
    (run / f"{cell}_qvcache" / "mem_r16x8_mem.json").write_text(json.dumps([
        snap("before_cache", 500), snap("after_init", 500 + cap * point / 1e6, capacity=cap),
        snap("end", 500 + cap * point / 1e6, vectors=cap)]))
    table = REPORT.build(run, cell, 0.01, (n_db, d, coord))
    rows = {r["system"]: r for r in table["rows"]}
    assert rows["aker"]["flag"] and rows["aker"]["implied_coord_bytes"] == pytest.approx(4.0, abs=0.05)
    assert rows["aker"]["ratio"] == pytest.approx(float32_slot / (48 + coord * d + (80 + coord * d + 32) / k), rel=0.01)
    assert rows["qvcache_r16x8"]["flag"] is False
    assert rows["recal"]["note"] == "no measurement" and "prox" in rows
    assert table["flagged"] == ["aker"] and "aker" in table["proposals"]
    REPORT.write(table, tmp_path / "out")
    assert (tmp_path / "out" / "memory_table.md").read_text().startswith("Memory check")
    assert (tmp_path / "out" / "memory_table.csv").exists() and json.loads((tmp_path / "out" / "memory_table.json").read_text())["cell"] == cell


def test_recal_row_uses_charged_bytes_and_working_state():
    snaps = [snap("before_sim", 2000), snap("warmup_end", 2100), snap("end", 2000 + 50, cached_vectors=1000, entries=20,
             charged_bytes={"pool": 30e6, "graph": 10e6}, aux_bytes={"total": 10e6})]
    row = REPORT.recal_row(snaps)
    assert row["charged_mb"] == 40.0 and row["uncharged_working_state_mb"] == 10.0 and row["measured_mb"] == 50.0
    assert row["ratio"] == pytest.approx(1.25, rel=0.01) and row["ratio_with_working_state"] == pytest.approx(1.0, rel=0.01)
    assert row["flag"] is True
