import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simulations" / "approximate_hits"))

import qv_bytes  # noqa: E402
import qv_det_final as fin  # noqa: E402

BUDGET = 73_480_000
D, COORD = 768, 4


def test_capacity_fits_budget_at_measured_regions():
    for dims, regions in ((16, 19877), (32, 59218)):
        cap = qv_bytes.capacity(BUDGET, D, COORD, dims, regions)
        used = cap * qv_bytes.point_bytes(D, COORD) + qv_bytes.fixed_bytes(D, dims, regions)
        assert cap % qv_bytes.QV_N_MINI == 0 and used <= BUDGET
        assert used + qv_bytes.QV_N_MINI * qv_bytes.point_bytes(D, COORD) > BUDGET
    assert qv_bytes.capacity(BUDGET, D, COORD, 32, 59218) < qv_bytes.capacity(BUDGET, D, COORD, 16, 19877)


def _setup(tmp_path, monkeypatch, end_regions):
    cell_dir = tmp_path / "w" / "b0.001"
    runs = cell_dir / "runs"
    runs.mkdir(parents=True)
    (cell_dir / "cell.json").write_text(json.dumps(dict(budget_bytes=BUDGET, native_coord_bytes=COORD, dim=D, budget=1000)))
    args = dict(D=0.0, mini=2, p=0.5, pca_dim=16, buckets=8)
    (runs / "D0_m2_p0.5_r16x8_q40000.json").write_text(json.dumps(
        dict(args=args, retention=0.95, hit_rate=0.5, pca_regions={"end": 19877})))
    calls = []

    def fake_run(w, b, name, extra):
        if (runs / f"{name}.json").exists():
            return
        calls.append((name, extra))
        cap = int(extra[extra.index("--capacity") + 1])
        charged = int(extra[extra.index("--regions-charged") + 1])
        n_end = end_regions(len(calls))
        capped = {"max_regions": int(extra[extra.index("--max-regions") + 1])} if "--max-regions" in extra else {}
        (runs / f"{name}.json").write_text(json.dumps(dict(
            args=dict(args, capacity=cap, regions_charged=charged, **capped), retention=0.95, hit_rate=0.4,
            pca_regions={"end": n_end})))

    monkeypatch.setattr(fin, "RES", tmp_path)
    monkeypatch.setattr(fin, "_run", fake_run)
    monkeypatch.setattr(sys, "argv", ["qv_det_final.py", "w:0.001", "--workers", "1"])
    return cell_dir, calls


def test_final_stage_sizes_each_configuration_at_its_prefix_regions(tmp_path, monkeypatch):
    cell_dir, calls = _setup(tmp_path, monkeypatch, lambda i: 19000)
    fin.main()
    assert len(calls) == 1
    out = json.loads((cell_dir / "final.json").read_text())
    assert out["regions_charged"] == 19877 and out["regions_within_charge"] is True
    assert out["capacity"] == qv_bytes.capacity(BUDGET, D, COORD, 16, 19877)


def test_final_stage_reruns_once_when_full_stream_regions_exceed_the_charge(tmp_path, monkeypatch):
    cell_dir, calls = _setup(tmp_path, monkeypatch, lambda i: 30000)
    fin.main()
    assert len(calls) == 2
    out = json.loads((cell_dir / "final.json").read_text())
    assert out["regions_charged"] == 30000 and out["regions_within_charge"] is True
    assert out["capacity"] == qv_bytes.capacity(BUDGET, D, COORD, 16, 30000)
    assert (cell_dir / "runs" / "first_full_D0_m2_p0.5_r16x8.json").exists()
    fin.main()
    assert len(calls) == 2


def test_infeasible_candidates_are_skipped_and_recorded(tmp_path, monkeypatch):
    cell_dir, _ = _setup(tmp_path, monkeypatch, lambda i: 19000)
    small = 14_000_000
    (cell_dir / "cell.json").write_text(json.dumps(dict(budget_bytes=small, native_coord_bytes=COORD, dim=D, budget=1000)))
    args = dict(D=0.0, mini=2, p=0.9, pca_dim=16, buckets=8)
    uncapped = (Path("a_q"), dict(args=dict(args), pca_regions={"end": 50000}))
    capped = (Path("b_q"), dict(args=dict(args, max_regions=1000), pca_regions={"end": 1000}))
    plan, infeasible = fin.feasible_candidates("w", "0.001", [uncapped, capped], "_q", 3)
    assert [t for t, _ in plan] == ["b"]
    assert [x["setting"] for x in infeasible] == ["a"] and infeasible[0]["max_regions"] == 0


def test_candidate_dropped_after_its_full_run_is_not_run_again(tmp_path, monkeypatch):
    cell_dir, _ = _setup(tmp_path, monkeypatch, lambda i: 19000)
    args = dict(D=0.0, mini=2, p=0.9, pca_dim=16, buckets=8)
    cand = [(Path("a_q"), dict(args=dict(args), pca_regions={"end": 1000})), (Path("b_q"), dict(args=dict(args), pca_regions={"end": 1000}))]
    (cell_dir / "runs" / "first_full_a.json").write_text("{}")
    plan, infeasible = fin.feasible_candidates("w", "0.001", cand, "_q", 3)
    assert [t for t, _ in plan] == ["b"] and [x["setting"] for x in infeasible] == ["a"]
    (cell_dir / "runs" / "full_a.json").write_text("{}")
    plan, infeasible = fin.feasible_candidates("w", "0.001", cand, "_q", 3)
    assert [t for t, _ in plan] == ["a", "b"] and not infeasible


def test_capped_candidates_are_confirmed_when_every_uncapped_one_outgrows_the_budget(tmp_path, monkeypatch):
    cell_dir, calls = _setup(tmp_path, monkeypatch, lambda i: 80000 if i == 1 else 3000)
    (cell_dir / "cell.json").write_text(json.dumps(dict(budget_bytes=14_000_000, native_coord_bytes=COORD, dim=D, budget=1000)))
    capped = dict(D=0.0, mini=2, p=0.9, pca_dim=16, buckets=8, max_regions=5000)
    (cell_dir / "runs" / "cap_q40000.json").write_text(json.dumps(
        dict(args=capped, retention=0.92, hit_rate=0.3, pca_regions={"end": 5000})))
    fin.main()
    out = json.loads((cell_dir / "final.json").read_text())
    assert out["setting"] == "cap" and out["max_regions"] == 5000
    assert out["regions_within_charge"] is True and out["regions_charged"] == 5000
    assert [name for name, _ in calls] == ["full_D0_m2_p0.5_r16x8", "full_cap"]
