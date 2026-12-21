"""Fix group D: Aker alias and entry accounting, QVCache infeasible cells, stamped baseline outputs, c01-clean-baselines."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent.parent
os.environ["RECAL_REPO"] = str(REPO)
sys.path.insert(0, str(REPO / "scripts" / "rounds"))

import baseline_settings as bs
import baseline_stamp
import aker_bytes
import aker_calibrate
import common
import qv_bytes

CLEAN = REPO / "scripts/rounds/c01-clean-baselines/clean.py"
M01_STATUS = ("ANNSCache Status\n  Total entries: 6807\n  Physical entries: 6796\n  Virtual entries: 11\n  Valid entries: 6807\n\n"
              "  Vector pool: VectorSlotPool Status: 59096 inserted out of total 59101, observed elements: 1\n")


def test_status_counts_and_ratios():
    st = aker_bytes.parse_status(M01_STATUS)
    assert st == dict(physical=6796, virtual=11, pool_inserted=59096, pool_total=59101)
    r = aker_bytes.ratios_of(st)
    assert r["entries_per_object"] == pytest.approx(6796 / 59096) and r["aliases_per_object"] == pytest.approx(11 / 59096)
    with pytest.raises(ValueError):
        aker_bytes.parse_status("no counts here")


def test_alias_bytes_and_the_per_slot_charge():
    assert aker_bytes.alias_bytes(100, 1) == 80 + 56 + 100 + 32
    assert aker_bytes.alias_bytes(768, 4) == 80 + 56 + 4 * 768 + 32
    r = dict(entries_per_object=0.2, aliases_per_object=0.5)
    per = aker_bytes.object_bytes(768, 4) + 0.2 * aker_bytes.entry_bytes(768, 4, 10) + 0.5 * aker_bytes.alias_bytes(768, 4)
    assert aker_bytes.slot_bytes(768, 4, 10, r) == pytest.approx(per)
    no_alias = aker_bytes.slot_bytes(768, 4, 10, r, aker=False)
    assert no_alias == pytest.approx(per - 0.5 * aker_bytes.alias_bytes(768, 4))


def test_aliases_shrink_the_pool_and_k_changes_entry_bytes():
    m = 0.01 * 10_000_000 * 768 * 4
    plain = aker_bytes.pool_slots(m, 768, 4, 10, dict(entries_per_object=0.2, aliases_per_object=0.0))
    heavy = aker_bytes.pool_slots(m, 768, 4, 10, dict(entries_per_object=0.2, aliases_per_object=1.0))
    assert heavy < 0.6 * plain
    r = dict(entries_per_object=0.2, aliases_per_object=0.0)
    assert aker_bytes.pool_slots(m, 768, 4, 100, r) < aker_bytes.pool_slots(m, 768, 4, 1, r)


def test_cache_bytes_from_a_status_stay_within_the_budget_sized_from_its_ratios():
    n, d, c, k = 10_000_000, 100, 1, 10
    ratios = aker_bytes.ratios_of(aker_bytes.parse_status(M01_STATUS))
    slots = bs.aker_pool_slots(0.01, n, d, c, k, ratios)
    status = f"Physical entries: {int(slots * ratios['entries_per_object'])}\nVirtual entries: {int(slots * ratios['aliases_per_object'])}\n" \
             f"{slots} inserted out of total {slots}"
    check = bs.aker_bytes_check(status, d, c, k, 0.01 * n * d * c)
    assert check["within"] and check["ratio"] == pytest.approx(1.0, abs=0.01)
    over = bs.aker_bytes_check(status.replace("Virtual entries: 0", "Virtual entries: 40000"), d, c, k, 0.01 * n * d * c)
    assert over["ratio"] >= check["ratio"]
    flood = f"Physical entries: {slots}\nVirtual entries: 0\n{slots} inserted out of total {slots}"
    assert not bs.aker_bytes_check(flood, d, c, k, 0.01 * n * d * c)["within"]
    prox = bs.aker_bytes_check("Physical entries: 10\nVirtual entries: 999\n20 inserted out of total 20", d, c, k, 1e9, aker=False)
    assert prox["charged_bytes"] == int(20 * aker_bytes.object_bytes(d, c) + 10 * aker_bytes.entry_bytes(d, c, k))


@pytest.fixture
def fake_cell(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RES", "res")
    monkeypatch.setattr(bs, "cell_geometry", lambda cell: (1_000_000, 100, 1))
    runs = []

    def fake_run(cmd, cwd=None, env=None, stdout=None, stderr=None):
        runs.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        pool = float(cmd[cmd.index("--pool-frac") + 1])
        k = int(cmd[cmd.index("--k") + 1])
        out.write_text(json.dumps(dict(status=f"Physical entries: {int(pool * 1e6 / 10)}\nVirtual entries: {k}\n"
                                              f"{int(pool * 1e6)} inserted out of total {int(pool * 1e6)}")))
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(aker_calibrate.subprocess, "run", fake_run)
    return runs


def test_pool_frac_calibrates_once_per_cell_budget_and_k(fake_cell):
    a = bs.pool_frac("c", 0.01, 10)
    assert len(fake_cell) == 1 and "--pool-frac" in fake_cell[0] and "--max-requests" in fake_cell[0]
    assert fake_cell[0][fake_cell[0].index("--max-requests") + 1] == str(bs.AKER_PREFIX)
    assert bs.pool_frac("c", 0.01, 10) == a and len(fake_cell) == 1
    bs.pool_frac("c", 0.01, 100)
    assert len(fake_cell) == 2
    calib = json.loads((Path(common.REPO) / "res/baselines/aker_tune_diskann/c/trace_b0.01/CALIB.json").read_text())
    assert calib["entries_per_object"] == pytest.approx(0.1, rel=1e-2) and calib["stamp"]["k"] == 10
    assert (Path(common.REPO) / "res/baselines/aker_tune_diskann_k100/c/trace_b0.01/CALIB.json").exists()


def test_calibration_with_another_stamp_is_redone(fake_cell, monkeypatch):
    bs.pool_frac("c", 0.01, 10)
    monkeypatch.setattr(bs, "AKER_PREFIX", 12345)
    monkeypatch.setattr(bs, "AKER_PREFIX_DRY", 12345)
    bs.pool_frac("c", 0.01, 10)
    assert len(fake_cell) == 2
    assert fake_cell[1][fake_cell[1].index("--max-requests") + 1] == "12345"
    assert (Path(common.REPO) / "res/baselines/aker_tune_diskann/c.stale1").exists() is False
    assert any(p.name.startswith("trace_b0.01.stale") for p in (Path(common.REPO) / "res/baselines/aker_tune_diskann/c").iterdir())


def test_failed_calibration_stops_the_step(fake_cell, monkeypatch):
    monkeypatch.setattr(aker_calibrate.subprocess, "run", lambda *a, **kw: type("R", (), {"returncode": 3})())
    with pytest.raises(SystemExit, match="calibration failed"):
        bs.pool_frac("c", 0.01, 10)


def test_old_and_vector_only_lines_need_no_calibration(fake_cell):
    assert bs.pool_frac("c", 0.01, 10, old=True) > 0 and bs.pool_frac("c", 0.01, 10, vec=True) == pytest.approx(0.01)
    assert fake_cell == []


def test_qv_capacity_raises_naming_the_cell():
    with pytest.raises(qv_bytes.InfeasibleBudget, match="spacev-aker-0.6-n1000000:b0.01") as e:
        qv_bytes.capacity(1_000_000, 100, 1, 32, 4096, cell="spacev-aker-0.6-n1000000:b0.01")
    assert e.value.fixed == qv_bytes.fixed_bytes(100, 32, 4096)
    assert qv_bytes.capacity(10_000_000, 100, 1, 32, 4096) == 15596
    with pytest.raises(qv_bytes.InfeasibleBudget):
        qv_bytes.capacity(qv_bytes.fixed_bytes(100, 32) + 3 * qv_bytes.point_bytes(100, 1), 100, 1, 32)


def test_qv_points_fails_for_the_scale_and_medrag_cells():
    with pytest.raises(qv_bytes.InfeasibleBudget, match="spacev-aker-0.6-n1000000"):
        bs.qv_points(0.01, 1_000_000, 100, 1, cell="spacev-aker-0.6-n1000000:b0.01")
    assert bs.qv_points(0.01, 3_000_000, 100, 1) > 0
    with pytest.raises(qv_bytes.InfeasibleBudget):
        bs.qv_points(0.01, 3_000_000, 100, 1, regions=59_218)


def test_infeasible_record(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "RES", str(tmp_path))
    monkeypatch.setattr(common, "DRY", False)
    d = bs.qv_cell_dir("c", 0.01, 10)
    d.mkdir(parents=True)
    assert bs.qv_infeasible("c", 0.01) is None
    try:
        qv_bytes.capacity(1_000_000, 100, 1, 32, 4096, cell="c:b0.01")
    except qv_bytes.InfeasibleBudget as e:
        bs.write_infeasible(d, "c", 0.01, 10, e)
    rec = bs.qv_infeasible("c", 0.01)
    assert rec["cell"] == "c" and rec["budget_bytes"] == 1_000_000 and rec["fixed_bytes"] > rec["budget_bytes"]


def test_sized_args_failure_names_the_cell(monkeypatch, tmp_path):
    sys.path.insert(0, str(REPO / "simulations" / "approximate_hits"))
    import qv_det_final as final

    d = tmp_path / "w" / "b0.01"
    d.mkdir(parents=True)
    (d / "cell.json").write_text(json.dumps(dict(budget_bytes=1_000_000, native_coord_bytes=1, dim=100)))
    monkeypatch.setattr(final, "RES", tmp_path)
    with pytest.raises(qv_bytes.InfeasibleBudget, match="w:b0.01"):
        final.sized_args("w", "0.01", dict(pca_dim=32), 4096)


def test_stamped_dir_is_kept_and_a_stale_one_set_aside(tmp_path):
    d = tmp_path / "trace_b0.01"
    stamp = dict(cell="c", budget=0.01, prefix=40000, grid=[1, 2])
    d.mkdir()
    (d / "old.json").write_text("{}")
    assert baseline_stamp.ensure_dir(d, stamp) is False
    assert (tmp_path / "trace_b0.01.stale1" / "old.json").exists() and not (d / "old.json").exists()
    (d / "new.json").write_text("{}")
    assert baseline_stamp.ensure_dir(d, stamp) is True and (d / "new.json").exists()
    assert baseline_stamp.ensure_dir(d, dict(stamp, grid=[1, 2, 3])) is False
    assert (tmp_path / "trace_b0.01.stale2" / "new.json").exists()


def test_stamped_file_check(tmp_path):
    f = tmp_path / "tuned.json"
    stamp = dict(a=1)
    assert baseline_stamp.ensure_file(f, stamp) is False
    f.write_text("{}")
    assert baseline_stamp.ensure_file(f, stamp) is True
    assert baseline_stamp.ensure_file(f, dict(a=2)) is False
    assert not f.exists() and (tmp_path / "tuned.json.stale1").exists()


def test_markers_carry_the_stamp(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    base = bs.aker_tune_marker("c", 0.01, 0.9, 10)
    assert base != bs.aker_tune_marker("c", 0.1, 0.9, 10) and base != bs.aker_tune_marker("c", 0.01, 0.9, 100)
    monkeypatch.setattr(bs, "PROX_GRID", [0.1, 0.2])
    assert bs.aker_tune_marker("c", 0.01, 0.9, 10) != base
    monkeypatch.setattr(common, "DRY", True)
    assert bs.aker_tune_marker("c", 0.01, 0.9, 10).split("_")[-1] != base.split("_")[-1]
    q = bs.qv_cell_marker("c", 0.01, 10)
    monkeypatch.setattr(bs, "QV_REGIONS", [(16, 8)])
    assert bs.qv_cell_marker("c", 0.01, 10) != q


def test_build_marker_follows_the_sources(monkeypatch, tmp_path):
    real = tmp_path / "simulations/approximate_hits/aker_real"
    real.mkdir(parents=True)
    monkeypatch.setattr(common, "REPO", tmp_path)
    first = bs.aker_build_marker()
    (real / "aker_shim.cc").write_text("// changed")
    assert bs.aker_build_marker() != first and first.endswith(".built") and "aker_filter_ef." in first


def test_build_command_creates_the_marker_the_step_expects(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "REPO", tmp_path)
    cmd = bs.aker_build_command()
    assert cmd.startswith("bash scripts/rounds/baseline_build_aker.sh") and cmd.endswith(f"touch {bs.aker_build_marker()}")


def test_tuned_file_of_another_stamp_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "REPO", tmp_path)
    path = tmp_path / bs.tuned_path("aker", "c", 0.01, 0.9, 10)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"aker": {}, "prox": {}, "stamp": "other"}))
    with pytest.raises(SystemExit, match="not stamped"):
        bs.timed_aker("aker", "c", 0.01, 0.9, 10, str(tmp_path / "o"))


def test_stamping_a_tuning_sets_the_old_tuned_files_aside(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RES", "res")
    tuned = tmp_path / bs.tuned_path("aker", "c", 0.01, 0.9, 10)
    tuned.parent.mkdir(parents=True)
    tuned.write_text("{}")
    folder = tmp_path / bs.calib_dir("c", 0.01, 10)
    folder.mkdir(parents=True)
    (folder / "prox_0.1.json").write_text("{}")
    assert bs.ensure_aker_dir("c", 0.01, 10) is False
    assert not tuned.exists() and tuned.with_name(tuned.name + ".stale").exists()
    assert (folder / baseline_stamp.STAMP_NAME).exists() and not (folder / "prox_0.1.json").exists()
    assert bs.ensure_aker_dir("c", 0.01, 10) is True


def test_bytes_check_file(monkeypatch, tmp_path):
    monkeypatch.setattr(bs, "cell_geometry", lambda cell: (1_000_000, 100, 1))
    (tmp_path / "aker.json").write_text(json.dumps(dict(aker_final_status=M01_STATUS)))
    bs.write_bytes_check("c", 0.01, 10, "aker", tmp_path)
    rec = json.loads((tmp_path / "bytes_check.json").read_text())
    assert rec["mode"] == "aker" and "within" in rec and rec["budget_bytes"] == 1_000_000
    (tmp_path / "aker.json").write_text("{}")
    bs.write_bytes_check("c", 0.01, 10, "prox", tmp_path)
    assert "error" in json.loads((tmp_path / "bytes_check.json").read_text())


# c01-clean-baselines
def make_aker_dir(res, name, cell, limits, stamped=False):
    d = res / "baselines" / name / cell / "trace_b0.01"
    d.mkdir(parents=True)
    for i, lim in enumerate(limits):
        (d / f"prox_{i}.json").write_text(json.dumps(dict(args=dict(max_requests=lim), summary={})))
    if stamped:
        (d / "STAMP.json").write_text("{}")
    return d


def make_qv_dir(res, name, cell, n, stamped=False):
    import numpy as np
    d = res / name / cell / "b0.01"
    (d / "runs").mkdir(parents=True)
    np.save(d / "stream.npy", np.zeros(n, dtype=np.int64))
    (d / "cell.json").write_text("{}")
    if stamped:
        (d / "STAMP.json").write_text("{}")
    return d


def run_clean(res, *extra):
    return subprocess.run([sys.executable, str(CLEAN), "--res", str(res), *extra], capture_output=True, text=True, check=True).stdout


def build_leftovers(res):
    made = dict(
        dry_aker=make_aker_dir(res, "aker_tune_diskann", "dry_cell", [15000, 15000, 30000]),
        real_prefix=make_aker_dir(res, "aker_tune_diskann", "real_cell", [40000, 40000]),
        real_full=make_aker_dir(res, "aker_tune_diskann_k100", "full_cell", [0, 40000]),
        stamped=make_aker_dir(res, "aker_tune_diskann", "stamped_cell", [15000], stamped=True),
        dry_qv=make_qv_dir(res, "qvcache_det_diskann", "dry_cell", 30000),
        real_qv=make_qv_dir(res, "qvcache_det_diskann", "real_cell", 1_000_000),
        stamped_qv=make_qv_dir(res, "qvcache_det_diskann", "stamped_cell", 100, stamped=True),
    )
    tuned = res / "baselines" / "tuned"
    tuned.mkdir(parents=True)
    for name, body in (("aker_dry_cell_b0.01_T0.9_k10.json", {}), ("aker_real_cell_b0.01_T0.9_k10.json", {}),
                       ("qvcache_dry_cell_b0.01_T0.9_k10.json", {}), ("aker_dry_cell_b0.01_T0.85_k10.json", {"stamp": "x"})):
        (tuned / name).write_text(json.dumps(body))
    (res / "qvcache_det").mkdir()
    (res / "qvcache_det" / "ok").write_text("x")
    (res / "baselines" / "tuned_settings.json").write_text("{}")
    return made


def test_c01_listing_removes_nothing_and_names_only_dry_leftovers(tmp_path):
    res = tmp_path / "res"
    made = build_leftovers(res)
    out = run_clean(res)
    assert "WOULD REMOVE" in out and out.count("WOULD REMOVE") == 4
    assert str(made["dry_aker"]) in out and str(made["dry_qv"]) in out
    assert "aker_dry_cell_b0.01_T0.9_k10.json" in out and "qvcache_dry_cell_b0.01_T0.9_k10.json" in out
    assert all(p.exists() for p in made.values())
    for kept in ("real_prefix", "real_full", "real_qv"):
        assert f"KEEP {made[kept]}" in out
    assert str(made["stamped"]) not in out and str(made["stamped_qv"]) not in out


def test_c01_delete_removes_exactly_the_listed(tmp_path):
    res = tmp_path / "res"
    made = build_leftovers(res)
    listed = run_clean(res)
    out = run_clean(res, "--delete")
    assert "4 entries removed" in out
    gone = {k for k, p in made.items() if not p.exists()}
    assert gone == {"dry_aker", "dry_qv"}
    tuned = res / "baselines" / "tuned"
    assert not (tuned / "aker_dry_cell_b0.01_T0.9_k10.json").exists() and not (tuned / "qvcache_dry_cell_b0.01_T0.9_k10.json").exists()
    assert (tuned / "aker_real_cell_b0.01_T0.9_k10.json").exists() and (tuned / "aker_dry_cell_b0.01_T0.85_k10.json").exists()
    assert (res / "qvcache_det" / "ok").exists() and (res / "baselines" / "tuned_settings.json").exists()
    assert "0 entries matched" in run_clean(res) and listed.count("WOULD REMOVE") == 4


def test_c01_round_files():
    d = REPO / "scripts/rounds/c01-clean-baselines"
    assert (d / "BRANCH").read_text().strip() == "recal"
    for ds in ("spacev", "triviaqa", "laion", "medrag"):
        text = (d / f"{ds}.sh").read_text()
        assert f"DS={ds}" in text and "c01-clean-baselines/clean.py" in text and "c00" not in text
