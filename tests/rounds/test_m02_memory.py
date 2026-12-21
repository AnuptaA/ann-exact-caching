"""m02-memory: cells, steps and the report against the audited byte models."""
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

import baseline_settings as bs
import aker_bytes
import common

ROUND = REPO / "scripts" / "rounds" / "m02-memory"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


JOBS = load("m02_jobs", ROUND / "jobs.py")
REPORT = load("m02_report", ROUND / "report.py")


def snap(label, anon_mb, **extra):
    return dict(label=label, anon_kb=int(anon_mb * 1e6 / 1024), **extra)


def test_round_files_and_cells():
    assert (ROUND / "BRANCH").read_text().strip() == "recal"
    for ds in ("spacev", "triviaqa", "laion", "medrag"):
        assert f"run.py m02-memory {ds}" in (ROUND / f"{ds}.sh").read_text()
    assert JOBS.cells("triviaqa") == [("triviaqa-ip-0.6", 0.01)]
    assert JOBS.cells("medrag") == [("medrag-ip-100k", 0.001)]
    assert JOBS.cells("spacev") == [] and JOBS.cells("laion") == []


def test_steps_cover_every_system_and_use_this_rounds_report():
    cell, budget = JOBS.cells("medrag")[0]
    steps = JOBS.post("medrag", cell, budget, 8)
    names = [s[0] for s in steps]
    assert names[:2] == ["build_aker", "build_qvcache"] and names[-1] == f"{cell}_report"
    for system in ("recal", "aker", "prox", "qvcell", "qvcache"):
        assert f"{cell}_{system}" in names
    cmds = {s[0]: s[1] for s in steps}
    assert "m02-memory/report.py" in cmds[f"{cell}_report"]
    assert "m02-memory" in str(JOBS.step_dir("medrag", cell, "recal"))


def test_report_uses_audited_models_and_reports_unexplained_share(tmp_path):
    n_db, d, coord, k = 10_000_000, 768, 4, 10
    slots = 70_000
    status = "Physical entries: 14000\nVirtual entries: 500\nVector pool: 70000 inserted out of total 70000, observed elements: 1"
    stored_bytes = aker_bytes.bytes_of(aker_bytes.parse_status(status), d, 4, k)
    run = tmp_path / "run"
    cell = "c"
    (run / f"{cell}_aker").mkdir(parents=True)
    (run / f"{cell}_aker" / "mem_aker.json").write_text(json.dumps([
        snap("before_create", 1000, pool_slots=slots), snap("warmup_end", 1000 + 100),
        snap("end", 1000 + stored_bytes * 1.25 / 1e6, status=status)]))
    (run / f"{cell}_qvcache").mkdir()
    cap = 50_000
    stored = cap * bs.qv_point_bytes(d, 4) + bs.qv_fixed_bytes(d, 16, 100)
    (run / f"{cell}_qvcache" / "mem_r16x8_mem.json").write_text(json.dumps([
        snap("before_cache", 500), snap("after_init", 500 + stored / 1e6, capacity=cap),
        snap("end", 500 + stored * 1.5 / 1e6, vectors=cap)]))
    (run / f"{cell}_qvcache" / "mem_r16x8.json").write_text(json.dumps({"pca_regions": {"end": 100}}))
    table = REPORT.build(run, cell, 0.01, (n_db, d, coord))
    rows = {r["system"]: r for r in table["rows"]}
    assert rows["aker"]["unexplained_share"] == pytest.approx(0.2, abs=0.01)
    assert rows["aker"]["ratio"] == pytest.approx(rows["aker"]["ratio_stored"], rel=0.001)
    assert rows["qvcache_r16x8"]["unexplained_share"] == pytest.approx(1 / 3, abs=0.01)
    assert "100 regions" in rows["qvcache_r16x8"]["config"]
    assert "proposals" not in table and "flagged" not in table
    REPORT.write(table, tmp_path / "out")
    text = (tmp_path / "out" / "memory_table.md").read_text()
    assert text.startswith("Memory check") and "unexplained_share" in text


def test_spacev_native_precision_charge_is_below_stored():
    assert bs.aker_object_bytes(100, 1) < bs.aker_object_bytes(100, 4)
    assert bs.qv_point_bytes(100, 1) < bs.qv_point_bytes(100, 4)
