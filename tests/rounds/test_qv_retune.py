import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simulations" / "approximate_hits"))

import qv_bytes  # noqa: E402
import qv_charge  # noqa: E402
import qv_det_final as fin  # noqa: E402
import qv_det_refine as ref  # noqa: E402
import qv_det_tune as tune  # noqa: E402
import qv_region_counts as rc  # noqa: E402

BUDGET, D, COORD = 73_480_000, 768, 4


def make_cell(tmp_path, monkeypatch, charge=True, counts=None):
    cell_dir = tmp_path / "w" / "b0.001"
    (cell_dir / "runs").mkdir(parents=True, exist_ok=True)
    (cell_dir / "cell.json").write_text(json.dumps(dict(budget_bytes=BUDGET, native_coord_bytes=COORD, dim=D, budget=1000)))
    if counts is not None:
        (cell_dir / "region_counts.json").write_text(json.dumps(counts))
    for mod in (qv_charge, fin, ref, tune, rc):
        monkeypatch.setattr(mod, "RES", tmp_path)
    if charge:
        monkeypatch.setenv("QV_CHARGE_REGIONS", "1")
    else:
        monkeypatch.delenv("QV_CHARGE_REGIONS", raising=False)
    return cell_dir


def test_charge_args_off_and_on(tmp_path, monkeypatch):
    make_cell(tmp_path, monkeypatch, charge=False, counts={"16x8": 20000})
    assert qv_charge.charge_args("w", "0.001", 16, 8) == []
    make_cell(tmp_path, monkeypatch, charge=True, counts={"16x8": 20000, "32x16": 60000})
    got = qv_charge.charge_args("w", "0.001", 16, 8)
    assert got == ["--capacity", str(qv_bytes.capacity(BUDGET, D, COORD, 16, 20000)), "--regions-charged", "20000"]
    capped = qv_charge.charge_args("w", "0.001", 32, 16, 5000)
    assert capped[3] == "5000" and capped[1] == str(qv_bytes.capacity(BUDGET, D, COORD, 32, 5000))
    with pytest.raises(SystemExit):
        qv_charge.charge_args("w", "0.001", 64, 8)


def test_charge_args_infeasible(tmp_path, monkeypatch):
    make_cell(tmp_path, monkeypatch, counts={"16x8": 10 ** 9})
    with pytest.raises(qv_bytes.InfeasibleBudget):
        qv_charge.charge_args("w", "0.001", 16, 8)


def test_refine_job_carries_charge_and_skips_infeasible(tmp_path, monkeypatch):
    make_cell(tmp_path, monkeypatch, counts={"16x8": 20000, "32x16": 10 ** 9})
    w, b, name, extra = ref.job("w", "0.001", 0.05, 2, 0.5, 16, 8)
    assert "--capacity" in extra and extra[extra.index("--regions-charged") + 1] == "20000"
    assert ref.job("w", "0.001", 0.05, 2, 0.5, 32, 16) is None


def test_tune_gives_each_setting_its_own_capacity(tmp_path, monkeypatch):
    cell_dir = make_cell(tmp_path, monkeypatch, counts={"16x8": 20000, "32x16": 60000})
    calls = []
    monkeypatch.setattr(tune, "prep_cell", lambda w, b: None)
    monkeypatch.setattr(tune, "_run", lambda w, b, name, extra: calls.append((name, extra)))
    monkeypatch.setattr(tune.qv_sweep, "summary", lambda cells: True)
    monkeypatch.setenv("QV_GRID_JSON", json.dumps([[0.0, 2, 0.5, 16, 8, 0], [0.0, 2, 0.5, 32, 16, 0]]))
    monkeypatch.setattr(sys, "argv", ["qv_det_tune.py", "w:0.001", "--workers", "1"])
    tune.main()
    caps = {name: int(extra[extra.index("--capacity") + 1]) for name, extra in calls}
    assert caps["D0_m2_p0.5_r16x8_q40000"] > caps["D0_m2_p0.5_r32x16_q40000"]
    assert cell_dir.exists()


def test_region_counts_collect(tmp_path, monkeypatch):
    cell_dir = make_cell(tmp_path, monkeypatch, charge=False)
    (cell_dir / "runs" / "regcount_r16x8.json").write_text(json.dumps(dict(pca_regions={"end": 1234})))
    assert rc.collect("w", "0.001") == {"16x8": 1234}


def until_floor_setup(tmp_path, monkeypatch, full_retention, until=True):
    cell_dir = make_cell(tmp_path, monkeypatch, charge=False)
    runs = cell_dir / "runs"
    for i, hit in enumerate((0.9, 0.8, 0.7, 0.6, 0.5)):          # prefix hit order a > b > c > d > e, all at the floor
        args = dict(D=0.0, mini=2, p=0.5, pca_dim=16, buckets=8 + i)
        (runs / f"s{i}_q40000.json").write_text(json.dumps(dict(args=args, retention=0.95, hit_rate=hit, pca_regions={"end": 1000})))
    calls = []

    def fake_run(w, b, name, extra):
        if (runs / f"{name}.json").exists():
            return
        calls.append(name)
        i = int(name[len("full_s"):])
        args = dict(D=0.0, mini=2, p=0.5, pca_dim=16, buckets=8 + i, capacity=int(extra[extra.index("--capacity") + 1]),
                    regions_charged=int(extra[extra.index("--regions-charged") + 1]))
        (runs / f"{name}.json").write_text(json.dumps(dict(args=args, retention=full_retention[i], hit_rate=0.5 - 0.01 * i,
                                                           pca_regions={"end": 900})))

    monkeypatch.setattr(fin, "_run", fake_run)
    monkeypatch.setattr(sys, "argv", ["qv_det_final.py", "w:0.001", "--workers", "1"] + (["--until-floor"] if until else []))
    return cell_dir, calls


def test_until_floor_runs_next_batch_when_first_misses(tmp_path, monkeypatch):
    cell_dir, calls = until_floor_setup(tmp_path, monkeypatch, [0.5, 0.6, 0.7, 0.95, 0.5])
    fin.main()
    assert calls == [f"full_s{i}" for i in range(5)]
    out = json.loads((cell_dir / "final.json").read_text())
    assert out["setting"] == "s3" and out["meets_target_fresh"] is True


def test_until_floor_stops_after_first_batch_that_meets(tmp_path, monkeypatch):
    cell_dir, calls = until_floor_setup(tmp_path, monkeypatch, [0.5, 0.95, 0.7, 0.95, 0.5])
    fin.main()
    assert calls == ["full_s0", "full_s1", "full_s2"]
    assert json.loads((cell_dir / "final.json").read_text())["setting"] == "s1"


def test_until_floor_reports_no_setting_only_when_none_meets(tmp_path, monkeypatch):
    cell_dir, calls = until_floor_setup(tmp_path, monkeypatch, [0.5, 0.6, 0.7, 0.8, 0.85])
    fin.main()
    assert len(calls) == 5
    out = json.loads((cell_dir / "final.json").read_text())
    assert out["meets_target_fresh"] is False and out["setting"] == "s4"


def test_without_flag_only_top_three(tmp_path, monkeypatch):
    cell_dir, calls = until_floor_setup(tmp_path, monkeypatch, [0.5, 0.6, 0.7, 0.95, 0.5], until=False)
    fin.main()
    assert calls == ["full_s0", "full_s1", "full_s2"]
    assert json.loads((cell_dir / "final.json").read_text())["meets_target_fresh"] is False


def test_list_out_is_read_only_and_ordered(tmp_path, monkeypatch):
    cell_dir, calls = until_floor_setup(tmp_path, monkeypatch, [0.9] * 5)
    out = tmp_path / "list.json"
    monkeypatch.setattr(sys, "argv", ["qv_det_final.py", "w:0.001", "--list-out", str(out)])
    fin.main()
    listing = json.loads(out.read_text())["cells"]["w:0.001"]
    assert [x["setting"] for x in listing] == [f"s{i}" for i in range(5)]
    assert calls == [] and not (cell_dir / "final.json").exists()


def test_list_out_without_prefix_runs_fails(tmp_path, monkeypatch):
    make_cell(tmp_path, monkeypatch, charge=False)
    monkeypatch.setattr(sys, "argv", ["qv_det_final.py", "w:0.001", "--list-out", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit):
        fin.main()


def test_stop_at_starts_no_batch_after_the_deadline_and_counts_tried(tmp_path, monkeypatch):
    cell_dir, calls = until_floor_setup(tmp_path, monkeypatch, [0.5, 0.6, 0.7, 0.8, 0.85])
    monkeypatch.setattr(sys, "argv", sys.argv + ["--stop-at", "2000-01-01T00:00:00Z", "--out-suffix", "_x"])
    fin.main()
    assert calls == []
    monkeypatch.setattr(sys, "argv", sys.argv[:-4] + ["--stop-at", "2999-01-01T00:00:00Z", "--batch-minutes", "55", "--out-suffix", "_x"])
    fin.main()
    tried = json.loads((cell_dir / "ext_tried_x.json").read_text())
    assert tried["settings_tried"] == 5 and tried["passed"] is False and tried["stopped_at_deadline"] is False


def test_existing_passing_run_ends_the_confirm_without_new_runs(tmp_path, monkeypatch):
    cell_dir, calls = until_floor_setup(tmp_path, monkeypatch, [0.5, 0.95, 0.7, 0.8, 0.85])
    fin.main()
    assert calls == ["full_s0", "full_s1", "full_s2"]
    calls.clear()
    fin.main()
    assert calls == []
