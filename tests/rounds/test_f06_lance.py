import json

import numpy as np
import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

from roundlib import REPO, fake_repo, load_jobs, parse  # isort: skip

import common
from simulations.approximate_hits import lance_report, miss_fetch

run = load_jobs("p13-lance")


def setup(dataset, monkeypatch, tmp_path, built=True):
    fake_repo(tmp_path, monkeypatch)
    cells = run.cells(dataset)
    for cell, budget in cells:
        tuning = tmp_path / common.tuning_file(cell, budget, run.DEEP.variant(dataset))
        tuning.parent.mkdir(parents=True, exist_ok=True)
        tuning.write_text(json.dumps({"stage1": {"ef": 16}}))
        if built:
            f = tmp_path / run.pq_dir(cell) / "ann_pq_compressed.bin"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"")
    return cells


def test_six_cells_two_budgets_one_seed(monkeypatch, tmp_path):
    seen = {}
    for dataset in common.CELLS:
        for cell, budget in setup(dataset, monkeypatch, tmp_path):
            for name, sets in run.jobs(dataset, cell, budget, 8):
                seen[name] = parse(common.run_command(sets))
    assert len(seen) == 12
    assert sorted(n for n in seen if n.startswith("medrag")) == ["medrag-ip-100k_R100_lancepq_s0", "medrag-ip-100k_b0.003_R100_lancepq_s0"]
    a = seen["spacev-aker-0.99_b0.1_R100_lancepq_s0"]
    assert a.budget == 0.1 and a.R == 100 and a.max_ball_k == 50 and a.core_shell_code == "pq" and a.f == 0.99 and a.seed == 0
    assert a.backend_file.endswith("backends/spacev-aker-0.99-lance/lance.npz") and a.core_pq_dir.endswith("backends/spacev-lancepq")
    assert seen["medrag-ip-100k_R100_lancepq_s0"].budget == 0.001 and a.miss_fetch == "auto"


def test_pq_is_built_first_when_missing(monkeypatch, tmp_path):
    cell, budget = setup("laion", monkeypatch, tmp_path, built=False)[0]
    calls = []
    monkeypatch.setattr(run.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    run.jobs("laion", cell, budget, 8)
    assert len(calls) == 1 and "lance_pq.py --cell rc-diffusiondb" in calls[0] and run.pq_dir(cell) in calls[0]
    setup("laion", monkeypatch, tmp_path)
    run.jobs("laion", cell, budget, 8)
    assert len(calls) == 1


def test_timed_run_and_report_steps(monkeypatch, tmp_path):
    cell, budget = setup("triviaqa", monkeypatch, tmp_path)[1]
    with pytest.raises(SystemExit):
        run.post("triviaqa", cell, budget, 8)
    lat = tmp_path / run.lat_file(cell)
    lat.parent.mkdir(parents=True, exist_ok=True)
    lat.write_bytes(b"")
    timed, report = run.post("triviaqa", cell, budget, 8)
    a = parse(timed[1])
    assert a.timing_every == 1 and a.timing_compose_every == 50 and a.log_served
    assert a.timing_compose.endswith("triviaqa-ip-0.6-lance/backend_s50_lat.npy") and a.seed == 0 and a.core_shell_code == "pq"
    assert "lance_report.py --cell triviaqa-ip-0.6" in report[1] and report[2].endswith("triviaqa-ip-0.6_b0.1_report/report.json") and "--tag _b0.1" in report[1]
    files = run.expected("triviaqa", cell, budget)
    assert f"{cell}_b0.1_R100_lancepq_timed_s0/ogreedy.json" in files and f"{cell}_b0.1_report/report.json" in files and len(files) == 6


def test_spacev_latency_file_fallback(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch)
    cell = "spacev-aker-0.6"
    assert run.lat_file(cell).endswith("timing_v6/spacev-aker-0.6-lance/backend_s50_lat.npy")
    alt = tmp_path / common.RES / "backend_timing" / f"{cell}-lance" / "lat_normal.npy"
    alt.parent.mkdir(parents=True)
    alt.write_bytes(b"")
    assert run.lat_file(cell).endswith("backend_timing/spacev-aker-0.6-lance/lat_normal.npy")
    steps = run.post("spacev", cell, 0.01, 8)
    assert parse(steps[0][1]).timing_compose_every == 50 and parse(steps[0][1]).timing_every == 1


def test_dry_run_short(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", True)
    cell, budget = setup("medrag", monkeypatch, tmp_path)[0]
    assert all(parse(common.run_command(s)).max_queries == 30000 for _, s in run.jobs("medrag", cell, budget, 8))


def fake_run(path, hit, warmup=0):
    batches = [{"t": 1000 * (i + 1), "n": 1000, "served": int(1000 * hit), "served_retention_sum": 920.0 * hit, "served_retention_exact_sum": 880.0 * hit}
               for i in range(10)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"args": {"warmup": warmup}, "log": batches, "timing": {"dt_ms": [1.0, 3.0]}}))


def test_report_models_rule_and_sync(tmp_path):
    runs, res = tmp_path / "runs", tmp_path / "res"
    for seed, hit in ((0, 0.4), (1, 0.5)):
        fake_run(runs / f"c_R100_lancepq_s{seed}" / "ogreedy.json", hit)
    fake_run(runs / "c_R100_lancepq_timed_s0" / "ogreedy.json", 0.45)
    d = res / "timing_v6" / "c-lance" / "depth"
    d.mkdir(parents=True)
    queries = {"normal": {"mean_ms": 100.0}, "deep_R100": {"mean_ms": 150.0}}
    (d / "lance_depth_latency.json").write_text(json.dumps({"queries": queries}))
    (d / "lance_s3_reads.json").write_text(json.dumps({"queries": {"normal": {"s3_reads_per_query": 20.0},
                                                                    "deep_R100": {"s3_reads_per_query": 30.0}}}))
    rep = lance_report.build("c", res, runs)
    assert rep["rule"] == "background" and rep["cache_ms"] == 2.0 and abs(rep["hit_rate"] - 0.45) < 1e-9
    assert rep["composed_ms_sync"] == miss_fetch.composed_ms(0.45, 2.0, 100.0, 150.0, "sync")
    assert rep["speedup_rule"] == rep["speedup_background"] > rep["speedup_sync"]
    assert abs(rep["s3_reads_per_query"]["background"] - 0.55 * 50.0) < 1e-9 and abs(rep["s3_reads_per_query"]["sync"] - 0.55 * 30.0) < 1e-9
    assert rep["seeds"]["0"]["windows"] == 2 and rep["seeds"]["0"]["windows_below_T"] == 0
    assert abs(rep["seeds"]["0"]["recall_of_hits"] - 0.92) < 1e-9
    assert abs(rep["seeds"]["0"]["recall_of_hits_exact_ranking"] - 0.88) < 1e-9


def test_report_reads_medrag_formula(tmp_path):
    runs, res = tmp_path / "runs", tmp_path / "res"
    fake_run(runs / "m_R100_lancepq_s0" / "ogreedy.json", 0.5)
    d = res / "timing_v6" / "m-lance"
    d.mkdir(parents=True)
    (d / "deep_curve.json").write_text(json.dumps({"settings": {"normal": {"mean_ms": 150.0, "s3_vectors_formula": 50},
                                                                 "deep_R100": {"mean_ms": 100.0, "s3_vectors_formula": 100}}}))
    rep = lance_report.build("m", res, runs)
    assert rep["rule"] == "sync" and rep["reads_unit"].startswith("vectors") and "composed_ms_sync" not in rep


def test_round_files():
    for d in ("spacev", "triviaqa", "laion", "medrag"):
        assert (REPO / "scripts/rounds/p13-lance" / f"{d}.sh").exists()
    assert (REPO / "scripts/rounds/p13-lance/BRANCH").read_text().strip() == "recal"
