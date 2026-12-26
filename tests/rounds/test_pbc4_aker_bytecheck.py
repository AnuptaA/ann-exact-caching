import importlib.util
import json
import os
import shlex
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
import baseline_settings as bs
ROUND = Path(__file__).resolve().parents[2] / "scripts" / "rounds" / "pbc4-aker-bytecheck"


def load_preflight():
    spec = importlib.util.spec_from_file_location("pbc4_preflight", ROUND / "preflight.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def jobs(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    return lib.load_jobs("pbc4-aker-bytecheck")


def test_cells_and_variants(jobs):
    assert jobs.cells("scale") == [] and jobs.variants(*jobs.cells("triviaqa")[0]) == []
    assert jobs.MODES == ("prox", "aker")
    assert {c for ds in jobs.DATASETS for c in jobs.cells(ds)} == {
        ("spacev-aker-0.6", 0.01), ("spacev-aker-0.99", 0.01), ("rc-diffusiondb", 0.01), ("medrag-ip-100k", 0.001),
        ("triviaqa-ip-0.6", 0.01)}
    kinds = {c: [(T, k, st, v) for T, k, st, v in jobs.variants(*c)] for c in jobs.cells("spacev") + jobs.cells("medrag")}
    assert len(kinds[("spacev-aker-0.99", 0.01)]) == 7 and len(kinds[("spacev-aker-0.6", 0.01)]) == 5
    assert (0.9, 10, "multishift", False) in kinds[("spacev-aker-0.6", 0.01)]
    assert {k for _, k, _, _ in kinds[("medrag-ip-100k", 0.001)]} == {1, 5, 10, 100}
    assert all(v is True for *_, v in kinds[("medrag-ip-100k", 0.001)][-1:])


def test_steps_are_untimed_and_gated_by_the_preflight(jobs):
    for ds in jobs.DATASETS:
        for cell, budget in jobs.cells(ds):
            steps = jobs.post(ds, cell, budget, 8)
            assert steps[0][0] == "preflight" and len({s[0] for s in steps}) == len(steps)
            assert not any(common.is_timed_step(s[0]) for s in steps)
            assert len(steps) == 1 + len(jobs.MODES) * len(jobs.variants(cell, budget))
            for name, cmd, marker, _ in steps[1:]:
                assert "run_one.py" in cmd and "--preflight" in cmd and marker.endswith("bytes_check.json")
            assert len(jobs.expected(ds, cell, budget)) == 2 * len(jobs.MODES) * len(jobs.variants(cell, budget))


def test_no_build_step(jobs):
    names = {s[0] for ds in jobs.DATASETS for c, b in jobs.cells(ds) for s in jobs.post(ds, c, b, 8)}
    assert not any("build" in n for n in names)


def test_dry_takes_one_of_each_kind(monkeypatch, jobs):
    full = len(jobs.variants("medrag-ip-100k", 0.001))
    monkeypatch.setattr(common, "DRY", True)
    assert len(jobs.variants("medrag-ip-100k", 0.001)) < full


def test_shim_dir_only_when_given(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "REPO", tmp_path)
    path = bs.tuned_path("aker", "spacev-aker-0.99", 0.01, 0.9, 10)
    (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / path).write_text(json.dumps({"aker": dict(series="init_at0.25_fs64_fc32", x=0.02), "prox": dict(series="prox_fs64_fc32", x=0.05),
                                             "stamp": bs.baseline_stamp.digest(bs.aker_stamp("spacev-aker-0.99", 0.01, 10))}))
    for mode in ("aker", "prox"):
        seen = []
        monkeypatch.setattr(bs.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or type("R", (), {"returncode": 0})())
        for shim_dir in (None, "/x/aker_old_shims"):
            assert bs.timed_aker(mode, "spacev-aker-0.99", 0.01, 0.9, 10, str(tmp_path / "o"), timed=False, shim_dir=shim_dir) == 0
        plain, shimmed = seen
        assert "AKER_SHIM_DIR" not in plain and "AKER_SHIM_DIR=/x/aker_old_shims" in shimmed
        assert plain == shimmed.replace(" AKER_SHIM_DIR=/x/aker_old_shims", "")
        assert "timing_compose" not in plain
        assert "AKER_FILTER_EF_SEARCH=64" in plain and "AKER_FILTER_EFS" not in plain


def build_tree(root, shim_age, lib_age, new_marker):
    real = root / "simulations/approximate_hits/aker_real"
    real.mkdir(parents=True)
    tp = root / "tp"
    for mode, (name, d) in load_preflight().SHIMS.items():
        (tp / d / "build/lib").mkdir(parents=True)
        (tp / d / "build/lib/libaker.so").write_bytes(b"x AKER_FILTER_EF_SEARCH AKER_FILTER_EF_CONSTRUCTION")
        (real / name).write_bytes(b"shim")
        os.utime(real / name, (shim_age, shim_age))
        os.utime(tp / d / "build/lib/libaker.so", (lib_age, lib_age))
    return tp


@pytest.mark.parametrize("shim_age,lib_age,new_marker,rebuilt,ok", [
    (50, 50, False, False, True), (200, 50, False, True, True), (50, 50, True, True, True), (50, 200, False, False, False)])
def test_preflight_rebuilds_into_a_new_directory_only_when_needed(monkeypatch, tmp_path, shim_age, lib_age, new_marker, rebuilt, ok):
    pre = load_preflight()
    tp = build_tree(tmp_path, shim_age, lib_age, new_marker)
    monkeypatch.chdir(tmp_path)
    built = []

    def fake_compile(tp_, mode, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / pre.SHIMS[mode][0]
        target.write_bytes(b"old shim")
        built.append(target)
        return target

    monkeypatch.setattr(pre, "compile_old_shim", fake_compile)
    monkeypatch.setattr(pre, "loaded_libaker", lambda shim, lib_dir, tp_: [str((lib_dir / "libaker.so").resolve())])
    res = pre.check_mode(tp, "prox", 100.0, new_marker, tp / "aker_old_shims")
    assert res["ok"] is ok
    if ok:
        assert res["rebuilt"] is rebuilt and bool(built) is rebuilt
        assert res["shim_dir"] == (str(tp / "aker_old_shims") if rebuilt else None)
    assert not (tmp_path / "simulations/approximate_hits/aker_real" / pre.SHIMS["prox"][0]).read_bytes() == b"old shim"


def test_preflight_rejects_vendored_filter_env_names(monkeypatch, tmp_path):
    pre = load_preflight()
    tp = build_tree(tmp_path, 50, 50, False)
    shim = tmp_path / "simulations/approximate_hits/aker_real" / pre.SHIMS["prox"][0]
    shim.write_bytes(b"AKER_FILTER_EFS")
    os.utime(shim, (50, 50))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pre, "loaded_libaker", lambda shim, lib_dir, tp_: [str((lib_dir / "libaker.so").resolve())])
    assert pre.check_mode(tp, "prox", 100.0, False, tp / "aker_old_shims")["ok"] is False


def test_preflight_rejects_another_loaded_library(monkeypatch, tmp_path):
    pre = load_preflight()
    tp = build_tree(tmp_path, 50, 50, False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pre, "loaded_libaker", lambda shim, lib_dir, tp_: ["/elsewhere/libaker.so"])
    res = pre.check_mode(tp, "prox", 100.0, False, tp / "aker_old_shims")
    assert res["ok"] is False and "loaded libaker" in res["why"]


def test_gate_covers_only_the_requested_modes(monkeypatch, tmp_path):
    pre = load_preflight()
    tp = build_tree(tmp_path, 50, 200, False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TP", str(tp))
    monkeypatch.setattr(pre, "loaded_libaker", lambda shim, lib_dir, tp_: [str((lib_dir / "libaker.so").resolve())])
    marker = tmp_path / "simulations/approximate_hits/aker_real" / pre.OLD_MARKER
    marker.write_text("")
    os.utime(marker, (100, 100))
    monkeypatch.setattr("sys.argv", ["preflight.py", "--modes", "prox", "--out", str(tmp_path / "out")])
    assert pre.main() == 1 and (tmp_path / "out" / "preflight.failed.json").exists()


def evidence_with(pre, extra_lines=(), files=None):
    diff = ["diff -ru a b", "--- a", "+++ b", "@@ -1 +1 @@"] + list(pre.INIT_PATCH) + list(extra_lines)
    files = files if files is not None else [f"Files /x/aker/{pre.PATCHED_FILE} and /x/aker_init/{pre.PATCHED_FILE} differ"]
    return dict(vs_aker=files, full_diff_vs_aker=diff)


def test_init_patch_only_is_recognised():
    pre = load_preflight()
    assert pre.is_init_patch_only(evidence_with(pre))
    assert not pre.is_init_patch_only(evidence_with(pre, ["+    int extra = 1;"]))
    assert not pre.is_init_patch_only(evidence_with(pre, files=["Files /x/aker/src/other.cc and /x/aker_init/src/other.cc differ"]))
    assert not pre.is_init_patch_only(evidence_with(pre, files=["a differs", "b differs"]))


@pytest.mark.parametrize("mode,patch_only,ok", [("aker", True, True), ("aker", False, False), ("prox", True, False)])
def test_rebuilt_library_is_accepted_only_for_the_init_patch(monkeypatch, tmp_path, mode, patch_only, ok):
    pre = load_preflight()
    tp = build_tree(tmp_path, 200, 200, False)
    monkeypatch.chdir(tmp_path)
    ev = evidence_with(pre) if patch_only else evidence_with(pre, ["+    int extra = 1;"])
    monkeypatch.setattr(pre, "source_evidence", lambda tp_, lib_dir: ev)
    monkeypatch.setattr(pre, "compile_old_shim", lambda tp_, m, out: (out.mkdir(parents=True, exist_ok=True), (out / pre.SHIMS[m][0]).write_bytes(b"old shim"))[0])
    monkeypatch.setattr(pre, "loaded_libaker", lambda shim, lib_dir, tp_: [str((lib_dir / "libaker.so").resolve())])
    res = pre.check_mode(tp, mode, 100.0, False, tp / "aker_old_shims")
    assert res["ok"] is ok
    assert res["same_source_rebuild"] is (mode == "aker" and patch_only)


def test_filter_env_override_and_prefix(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "REPO", tmp_path)
    cell = "triviaqa-ip-0.6"
    path = bs.tuned_path("aker", cell, 0.01, 0.9, 10)
    (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / path).write_text(json.dumps({"prox": dict(series="prox_fs64_fc32", x=0.03), "aker": dict(series="init_at0.5", x=0.04),
                                             "stamp": bs.baseline_stamp.digest(bs.aker_stamp(cell, 0.01, 10))}))
    seen = []
    monkeypatch.setattr(bs.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or type("R", (), {"returncode": 0})())
    for env in (None, {}, {"AKER_FILTER_EF_SEARCH": 8, "AKER_FILTER_EF_CONSTRUCTION": 4}):
        assert bs.timed_aker("prox", cell, 0.01, 0.9, 10, str(tmp_path / "o"), timed=False, filter_env=env, max_queries=30000) == 0
    tuned, unset, other = seen
    assert "AKER_FILTER_EF_SEARCH=64" in tuned and "AKER_FILTER_EF_CONSTRUCTION=32" in tuned
    assert "AKER_FILTER" not in unset
    assert "AKER_FILTER_EF_SEARCH=8" in other and "AKER_FILTER_EF_CONSTRUCTION=4" in other
    assert all("--max-queries 30000" in c for c in seen)
