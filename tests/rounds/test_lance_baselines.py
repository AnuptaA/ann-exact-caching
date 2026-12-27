import json
import os
import sys
from pathlib import Path

os.environ.setdefault("RECAL_BUCKET", "test")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rounds"))
import lance_baselines as lb  # noqa: E402
import lance_round  # noqa: E402


def write_run(folder, series, x, hit, ret):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{series}_{x:g}.json").write_text(json.dumps({"summary": {"hit_rate": hit, "retention_vs_backend": ret}}))


def test_eligible_needs_recall_and_charge():
    assert lb.eligible(dict(recall_of_hits=0.89, charge_ratio=1.01))
    assert not lb.eligible(dict(recall_of_hits=0.8899, charge_ratio=1.0))
    assert not lb.eligible(dict(recall_of_hits=0.95, charge_ratio=1.02))


def test_aker_ranking_orders_by_prefix_hit_and_skips_pick(tmp_path, monkeypatch):
    monkeypatch.setattr(lb, "REPO", tmp_path)
    folder = tmp_path / lb.bs.aker_tune_dir(10) / "cell" / "trace_b0.01_pre"
    write_run(folder, "init_at0.9", 0.1, 0.009, 0.90)
    write_run(folder, "init_at0.5", 0.3, 0.007, 0.90)
    write_run(folder, "init_at0.5", 0.4, 0.012, 0.85)
    write_run(folder, "prox", 0.1, 0.010, 0.90)
    assert lb.aker_ranking("cell", 0.01, "aker", ("init_at0.9", 0.1)) == [("init_at0.5", 0.3)]
    assert lb.aker_ranking("cell", 0.01, "prox", ("none", 0.0)) == [("prox", 0.1)]


def test_every_cell_has_a_qvcache_pick():
    cells = {c for d in lance_round.BUDGETS.values() for c in d}
    assert cells == set(lb.QV_PICK)
    assert len(cells) == 12


def test_triviaqa_cells_follow_zipf_and_label(monkeypatch):
    monkeypatch.delenv("RECAL_S3_LABEL", raising=False)
    monkeypatch.delenv("RECAL_LB_ZIPF", raising=False)
    assert len(lance_round.cells("triviaqa")) == 4
    monkeypatch.setenv("RECAL_S3_LABEL", "triviaqa2")
    assert lance_round.cells("triviaqa") == []
    monkeypatch.setenv("RECAL_LB_ZIPF", "0.99")
    assert {c for c, _ in lance_round.cells("triviaqa")} == {"triviaqa-ip-0.99"}
    monkeypatch.delenv("RECAL_S3_LABEL")
    monkeypatch.setenv("RECAL_LB_ZIPF", "0.6")
    assert {c for c, _ in lance_round.cells("triviaqa")} == {"triviaqa-ip-0.6"}
