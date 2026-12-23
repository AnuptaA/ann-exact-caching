import json
import sys

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

from roundlib import REPO, fake_repo, load_jobs  # isort: skip

run = load_jobs("p38-qv-reselect")


def test_cells_and_targets_per_dataset(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch)
    assert run.cells("triviaqa") == [("triviaqa-ip-0.6", 0.01), ("triviaqa-ip-0.99", 0.01)]
    assert run.cells("medrag") == [("medrag-ip-100k", 0.001)]
    assert run.cells("laion") == []
    names = [s[0] for s in run.post("medrag", "medrag-ip-100k", 0.001, 4)]
    assert names == ["medrag-ip-100k_b0.001_runs_before", "medrag-ip-100k_b0.001_final_T0.8_reselect",
                     "medrag-ip-100k_b0.001_final_T0.85_reselect", "medrag-ip-100k_b0.001_final_T0.95_reselect",
                     "medrag-ip-100k_b0.001_runs_after"]


def test_final_step_keeps_the_earlier_final_file(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch)
    name, cmd, marker, keep = run.final_step("triviaqa", "triviaqa-ip-0.99", 0.01, 0.8)
    assert marker.endswith("final_T0.8_reselect.json") and keep == [marker]
    assert "--top 10" in cmd and "--pool-full" in cmd and "--out-suffix _reselect" in cmd and "--target 0.8" in cmd


def test_pool_adds_other_full_runs_without_duplicates(monkeypatch, tmp_path):
    monkeypatch.setenv("RECAL_REPO", str(tmp_path))
    monkeypatch.setenv("QV_RES", "qv")
    sim = str(REPO / "simulations" / "approximate_hits")
    monkeypatch.syspath_prepend(sim)
    for name in ("qv_det_final", "qv_sweep"):
        sys.modules.pop(name, None)
    final = pytest.importorskip("qv_det_final")
    runs = final.runs_dir("w", "0.01")
    runs.mkdir(parents=True)
    for tag in ("a", "b", "c"):
        (runs / f"full_{tag}.json").write_text(json.dumps({"retention": 0.9, "hit_rate": 0.1}))
    (runs / "first_full_d.json").write_text("{}")
    pooled = final.with_all_full_runs("w", "0.01", [("b", {"x": 1})])
    assert pooled == [("b", {"x": 1}), ("a", None), ("c", None)]
