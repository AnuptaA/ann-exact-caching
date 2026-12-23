"""The round scripts: every smoke command parses, jobs skip when done, and missing inputs fail with a marker."""
import importlib.util
import json
import os
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent.parent
os.environ["RECAL_REPO"] = str(REPO)

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")
sys.path.insert(0, str(REPO / "scripts" / "rounds"))

import common
from simulations.approximate_hits.online_sim import make_parser


def load_jobs(rnd):
    spec = importlib.util.spec_from_file_location("jobs", REPO / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("dataset", list(common.CELLS))
def test_smoke_commands_parse(dataset):
    cell, budget = common.CELLS[dataset]
    for name, sets in load_jobs("r00-smoke").jobs(dataset, cell, budget, 8):
        tokens = shlex.split(common.run_command(sets))
        args = make_parser().parse_args(tokens[[i for i, t in enumerate(tokens) if t.endswith("online_sim.py")][0] + 1:])
        assert args.max_queries == 30000 and args.backend_target == "0.95" and args.seed == 0
        assert args.out.endswith(f"r00-smoke/{dataset}/{name}")


def test_update_jobs_only_on_update_datasets():
    jobs = lambda d: [n for n, _ in load_jobs("r00-smoke").jobs(d, *common.CELLS[d], 8)]
    assert "upd_requery" in jobs("spacev") and "upd_requery" in jobs("triviaqa")
    assert "upd_requery" not in jobs("laion") and "upd_requery" not in jobs("medrag")


def test_every_round_names_the_branch():
    for rnd in ("r00-smoke",):
        assert (REPO / "scripts" / "rounds" / rnd / "BRANCH").read_text().strip() == "recal"
        for d in common.CELLS:
            assert (REPO / "scripts" / "rounds" / rnd / f"{d}.sh").exists()


def test_missing_inputs_fail_with_a_marker_and_done_jobs_skip(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(common, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(common, "sync", lambda *a: 0)
    sets = ["prep=results/none", "backend_file=results/none/diskann.npz", "stream=trace"]
    name, status = common.run_job("rX", "spacev", "j", sets, 60)
    assert status.startswith("missing") and (tmp_path / "runs/rX/spacev/j/FAILED").exists()
    (tmp_path / "runs/rX/spacev/j/DONE").write_text("rc 0\n")
    assert common.run_job("rX", "spacev", "j", sets, 60)[1] == "skipped"


def test_native_pool_job_only_where_native_differs_from_float32():
    jobs = lambda d: [n for n, _ in load_jobs("r00-smoke").jobs(d, *common.CELLS[d], 8)]
    assert "bytes_native" in jobs("spacev") and "bytes_native" in jobs("laion")
    assert "bytes_native" not in jobs("triviaqa") and "bytes_native" not in jobs("medrag")


def test_publish_ready_is_per_dataset_and_never_overwrites(monkeypatch):
    import publish

    store = {"ops/status/recal-laion.READY", "ops/status/recal-laion.layout",
             "ops/status/recal-medrag.READY", "ops/status/recal-medrag.layout",
             "ops/rounds/r00-smoke/medrag.sh"}
    uploads = []

    class FakeS3:
        def list_objects_v2(self, Bucket, Prefix, MaxKeys, **kw):
            keys = sorted(k for k in store if k.startswith(Prefix))
            return {"KeyCount": len(keys), "Contents": [{"Key": k} for k in keys]}

        def upload_file(self, path, bucket, key):
            uploads.append(key)
            store.add(key)

        def put_object(self, Bucket, Key, Body):
            assert Body.decode().splitlines()[1] == "PIN=" + "a" * 40
            uploads.append(Key)
            store.add(Key)

    pin = "a" * 40
    done = publish.publish_ready(FakeS3(), "r00-smoke", ["spacev", "laion", "medrag"], pin)
    assert done == ["laion"]
    assert uploads == ["ops/rounds/r00-smoke/BRANCH", "ops/rounds/r00-smoke/laion.sh"]
    assert publish.publish_ready(FakeS3(), "r00-smoke", ["laion", "medrag"], pin) == []


def test_publish_refuses_a_round_that_sorts_before_the_latest_one(monkeypatch):
    import publish

    store = {"ops/status/recal-laion.READY", "ops/status/recal-laion.layout",
             "ops/rounds/p04-qvcache/laion.sh", "ops/rounds/p11-updates/spacev.sh",
             "ops/rounds/r12-indexed/laion.sh"}

    class FakeS3:
        def list_objects_v2(self, Bucket, Prefix, MaxKeys, **kw):
            keys = sorted(k for k in store if k.startswith(Prefix))
            return {"KeyCount": len(keys), "Contents": [{"Key": k} for k in keys]}

    assert publish.latest_round(FakeS3(), "laion") == "p04-qvcache"
    assert publish.latest_round(FakeS3(), "medrag") is None
    with pytest.raises(SystemExit, match="sorts before"):
        publish.check_order(FakeS3(), "p03-aker", ["laion"])
    publish.check_order(FakeS3(), "p03-aker", ["medrag"])
    publish.check_order(FakeS3(), "p05-x", ["laion"])
    with pytest.raises(SystemExit):
        publish.publish_ready(FakeS3(), "p03-aker", ["laion"], "a" * 40)


def test_update_jobs_use_the_exact_backend():
    import importlib.util

    spec = importlib.util.spec_from_file_location("r00jobs", REPO / "scripts/rounds/r00-smoke/jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, sets in mod.jobs("triviaqa", "triviaqa-ip-0.6", 0.01, 4):
        has_labels = any(s.startswith("backend_file=") for s in sets)
        assert has_labels == (not name.startswith("upd_")), name
        make_parser()


def fake_core(monkeypatch, tmp_path):
    core = tmp_path / "cachecore"
    core.mkdir()
    (core / "cachecore.cpp").write_text("int a;\n")
    (core / "build.sh").write_text("true\n")
    (core / "_cachecore.cpython-311-x.so").write_bytes(b"binary")
    monkeypatch.setattr(common, "CORE_DIR", core)
    monkeypatch.setattr(common, "core_has_bindings", lambda: True)
    return core


def test_core_is_current_needs_a_hash_of_the_checked_out_source(monkeypatch, tmp_path):
    core = fake_core(monkeypatch, tmp_path)
    assert not common.core_is_current()
    (core / common.SRC_HASH_FILE).write_text(common.core_source_hash() + "\n")
    assert not common.core_is_current()
    (core / common.SO_HASH_FILE).write_text(common.core_so_hash() + "\n")
    assert common.core_is_current()
    (core / "_cachecore.cpython-311-x.so").write_bytes(b"rebuilt from other source")
    assert not common.core_is_current()
    (core / "_cachecore.cpython-311-x.so").write_bytes(b"binary")
    assert common.core_is_current()
    (core / "cachecore.cpp").write_text("int b;\n")
    assert not common.core_is_current()


def test_ensure_core_rebuilds_on_a_source_change_without_a_new_binding(monkeypatch, tmp_path):
    core = fake_core(monkeypatch, tmp_path)
    (core / common.SRC_HASH_FILE).write_text(common.core_source_hash() + "\n")
    (core / common.SO_HASH_FILE).write_text(common.core_so_hash() + "\n")
    builds = []
    monkeypatch.setattr(common.subprocess, "run", lambda *a, **k: builds.append(a[0]))
    common.ensure_core()
    assert builds == []
    (core / "cachecore.cpp").write_text("int graph_bytes_plus_36;\n")
    common.ensure_core()
    assert len(builds) == 1
    assert (core / common.SRC_HASH_FILE).read_text().strip() == common.core_source_hash()


def test_core_record_has_source_and_binary_hashes(monkeypatch, tmp_path):
    core = fake_core(monkeypatch, tmp_path)
    (core / common.SRC_HASH_FILE).write_text("abc\n")
    rec = common.core_record()
    assert rec["core_src_hash"] == common.core_source_hash()
    assert len(rec["core_so_hash"]) == 64 and rec["core_built_from"] == "abc"


def test_job_records_are_never_overwritten(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(common, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "sync", lambda *a: 0)
    monkeypatch.setattr(common, "installed_versions", lambda: {})
    monkeypatch.setattr(common, "core_record", lambda: {"core_src_hash": "s", "core_so_hash": "b", "core_built_from": "s"})
    marker = tmp_path / "m"
    out = tmp_path / "runs/rX/spacev/p"
    assert common.run_post("rX", "spacev", "p", "echo hi", "m", [])[1] == "ok"
    first = (out / "job.json").read_text()
    marker.write_text("x")
    assert common.run_post("rX", "spacev", "p", "echo hi", "m", [])[1] == "skipped"
    assert (out / "job.json").read_text() == first
    assert len(json.loads((out / "job.skipped.json").read_text())) == 1
    assert (out / "log.txt").read_text() == "hi\n"


def test_a_rerun_archives_the_failed_attempt_and_clears_its_marker(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(common, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "sync", lambda *a: 0)
    monkeypatch.setattr(common, "installed_versions", lambda: {})
    monkeypatch.setattr(common, "core_record", lambda: {})
    out = tmp_path / "runs/rX/spacev/p"
    assert common.run_post("rX", "spacev", "p", "exit 3", "never", [])[1].startswith("failed")
    assert (out / "FAILED").exists()
    assert common.run_post("rX", "spacev", "p", "echo ok", "never", [])[1] == "ok"
    assert (out / "DONE").exists() and not (out / "FAILED").exists()
    assert len(list(out.glob("job.2*.json"))) == 1


def test_every_cell_gets_a_search_list():
    for dataset, (cell, budget) in common.CELLS.items():
        sets = common.base_sets(cell, budget, "out", 100, 1)
        ef1 = [s for s in sets if s.startswith("core_ef1=")]
        assert len(ef1) == 1 and int(ef1[0].split("=")[1]) > 0, dataset


def test_package_pins(monkeypatch):
    assert common.packages_to_install({"scikit-learn": "1.6.1", "scipy": "1.13.1", "hnswlib": "0.7.0"}) == []
    got = common.packages_to_install({"scikit-learn": "1.8.0", "scipy": None, "hnswlib": None})
    assert got == ["scikit-learn==1.6.1", "scipy==1.13.1", "hnswlib==0.8.0"]


def test_installed_versions_reads_the_environment(monkeypatch):
    monkeypatch.setattr(common, "PY", sys.executable)
    versions = common.installed_versions()
    assert set(versions) == set(common.RECORDED) and versions["numpy"]



def test_core_build_gets_an_absolute_interpreter(monkeypatch, tmp_path):
    calls = []
    fake_core(monkeypatch, tmp_path)
    monkeypatch.setattr(common, "core_is_current", lambda: bool(calls))
    monkeypatch.setattr(common.subprocess, "run", lambda *a, **k: calls.append(k["env"]["PY"]))
    common.ensure_core()
    assert Path(calls[0]).is_absolute()


def _jobs_module(rnd):
    import importlib.util

    spec = importlib.util.spec_from_file_location("jobs_" + rnd.replace("-", "_"), REPO / "scripts/rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.real_tuning
def test_ef1_round_saves_a_state_and_tunes_every_decision_cell(monkeypatch, tmp_path):
    mod = _jobs_module("r00f-ef1")
    monkeypatch.setattr(common, "REPO", tmp_path)
    seen = []
    for dataset in common.CELLS:
        for cell, budget in mod.cells(dataset):
            (name, sets), = mod.jobs(dataset, cell, budget, 4)
            assert f"save_state={mod.state_file(cell, budget)}" in sets and "max_queries=21000" in sets
            assert not any(s.startswith("core_ef1=") and s != f"core_ef1={common.EF1_DESIGN[common.family(cell)]}" for s in sets)
            cmd = common.run_command(sets)
            make_parser().parse_args(shlex.split(cmd.split("online_sim.py", 1)[1]))
            step = mod.post(dataset, cell, budget, 16)
            assert step[0] == f"tune_{cell}" and f"--workload {cell}" in step[1] and step[2] == common.tuning_file(cell, budget)
            seen.append(cell)
    assert seen == ["spacev-aker-0.6", "spacev-aker-0.99", "triviaqa-ip-0.6", "triviaqa-ip-0.99", "rc-diffusiondb", "medrag-ip-100k"]


@pytest.mark.real_tuning
def test_ef1_round_skips_a_tuned_cell(monkeypatch, tmp_path):
    mod = _jobs_module("r00f-ef1")
    monkeypatch.setattr(common, "REPO", tmp_path)
    path = tmp_path / common.tuning_file("rc-diffusiondb", 0.01)
    path.parent.mkdir(parents=True)
    path.write_text('{"stage1": {"ef": 192}}')
    assert mod.jobs("laion", "rc-diffusiondb", 0.01, 4) == []
    assert "core_ef1=192" in common.base_sets("rc-diffusiondb", 0.01, "out", 100, 1)


def test_ensure_packages_without_an_installer(monkeypatch, capsys):
    monkeypatch.setattr(common, "installer", lambda: None)
    monkeypatch.setattr(common, "installed_versions",
                        lambda: {"scikit-learn": "1.8.0", "scipy": "1.14.0", "hnswlib": "0.8.0"})
    common.ensure_packages()
    assert "differ from the pins" in capsys.readouterr().out
    monkeypatch.setattr(common, "installed_versions",
                        lambda: {"scikit-learn": None, "scipy": "1.13.1", "hnswlib": "0.8.0"})
    with pytest.raises(SystemExit):
        common.ensure_packages()


def test_installer_prefers_pip_then_uv(monkeypatch):
    monkeypatch.setattr(common, "PY", sys.executable)
    assert common.installer()[1:3] == ["-m", "pip"]


def test_uv_install_targets_the_venv_interpreter_not_its_resolved_target(monkeypatch, tmp_path):
    link = tmp_path / "venv-python"
    link.symlink_to(sys.executable)
    monkeypatch.setattr(common, "PY", str(link))
    monkeypatch.setattr(common.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 1})())
    monkeypatch.setattr(common.shutil, "which", lambda name: "/usr/bin/uv")
    assert common.installer()[-1] == str(link)


def test_main_writes_its_summary_when_every_job_is_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(common, "ensure_packages", lambda: None)
    monkeypatch.setattr(common, "ensure_core", lambda: None)
    monkeypatch.setattr(common, "sync", lambda *a, **k: 0)
    mod = _jobs_module("r00f-ef1")
    monkeypatch.setattr(mod, "jobs", lambda *a: [])
    monkeypatch.setattr(mod, "post", lambda *a: None)
    monkeypatch.setattr(common.importlib.util, "module_from_spec", lambda spec: mod)
    monkeypatch.setattr(common.importlib.util, "spec_from_file_location",
                        lambda *a: type("S", (), {"loader": type("L", (), {"exec_module": lambda self, m: None})()})())
    assert common.main("r00f-ef1", "laion") == 0
    assert (tmp_path / "logs" / "r00f-ef1" / "laion_summary.json").exists()


def _fake_tuning(tmp_path, monkeypatch, tune):
    import json

    monkeypatch.setattr(common, "REPO", tmp_path)
    for dataset in common.CELLS:
        for cell, budget in tune.cells(dataset):
            for name, _, _ in tune.variants(dataset) + [("", 0, "")]:
                f = tmp_path / common.tuning_file(cell, budget, name or None)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"stage1": {"ef": 16}}))


def test_r01_counts_and_commands_parse(monkeypatch, tmp_path):
    tune, acc = load_jobs("r01a-tune"), load_jobs("r01b-accounting")
    _fake_tuning(tmp_path, monkeypatch, tune)
    expect = {"spacev": 14, "triviaqa": 8, "laion": 4, "medrag": 4}     # per seed, summed over the cells
    for dataset, per_seed in expect.items():
        jobs = [j for cell, budget in acc.cells(dataset) for j in acc.jobs(dataset, cell, budget, 8)]
        assert len(jobs) == 2 * per_seed
        for name, sets in jobs:
            cmd = common.run_command(sets)
            make_parser().parse_args(shlex.split(cmd.split("online_sim.py", 1)[1]))
    assert [v[0] for v in tune.variants("spacev")] == [f"{p}_m{m}" for p in ("f32", "native") for m in (8, 16, 32)]
    assert [v[0] for v in tune.variants("laion")] == ["f32_m8", "f32_m16", "f32_m32"]


@pytest.mark.real_tuning
def test_r01_runs_read_the_tuned_search_list_of_their_variant(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RES", "res")
    acc = load_jobs("r01b-accounting")
    cell, budget = acc.cells("medrag")[0]
    with pytest.raises(SystemExit):
        acc.jobs("medrag", cell, budget, 8)
    for tail, ef in (("f32_m8", 16), ("f32_m16", 32), ("f32_m32", 64), (None, 64)):
        f = tmp_path / common.tuning_file(cell, budget, tail)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"stage1": {"ef": ef}}))
    sets = dict(j for j in acc.jobs("medrag", cell, budget, 8))
    assert "core_ef1=16" in sets[f"{cell}_f32_m8_s0"] and "graph_m=8" in sets[f"{cell}_f32_m8_s0"]
    assert "core_ef1=64" in sets[f"{cell}_f32_m32_s1"] and "seed=1" in sets[f"{cell}_f32_m32_s1"]
    assert not any(s.startswith("max_queries") for s in sets[f"{cell}_v9_s0"])


def test_tune_post_returns_one_step_per_variant():
    tune = load_jobs("r01a-tune")
    cell, budget = tune.cells("spacev")[0]
    steps = tune.post("spacev", cell, budget, 4)
    assert len(steps) == 6 and "--graph-m 8" in steps[0][1] and "--state" in steps[0][1]


def test_working_state_report_leaves_out_cand_vectors(tmp_path):
    import json

    aux = {"cand_ids": 4, "cand_vectors": 1000, "scoring_set": 10, "cal_labels": 20, "credits": 6, "total": 1040}
    log = [{"aux_bytes": aux, "charged_bytes": {"pool": 150.0, "graph": 50.0}}]
    (tmp_path / "ogreedy.json").write_text(json.dumps({"log": log}))
    rep = common.working_state_report(tmp_path)
    assert rep["total"] == 40 and rep["budget_bytes"] == 200 and rep["share_of_budget"] == 0.2
    assert common.working_state_report(tmp_path / "none") is None


def test_r01a_state_commands_parse_and_carry_the_variant(monkeypatch, tmp_path):
    tune = load_jobs("r01a-tune")
    monkeypatch.setattr(common, "REPO", tmp_path)
    for dataset in common.CELLS:
        for cell, budget in tune.cells(dataset):
            jobs = tune.jobs(dataset, cell, budget, 8)
            assert len(jobs) == len(tune.variants(dataset))
            for name, sets in jobs:
                cmd = common.run_command(sets)
                make_parser().parse_args(shlex.split(cmd.split("online_sim.py", 1)[1]))
                assert "memory_accounting=bytes" in sets and "max_queries=21000" in sets
                variant = name.split(f"state_{cell}_")[1]
                assert f"save_state={common.state_file(cell, budget, variant)}" in sets


@pytest.mark.real_tuning
def test_r02_arms_reuse_the_r01_choice_and_time_every_arm(monkeypatch, tmp_path):
    import json

    shells = load_jobs("r02-shells")
    tune = load_jobs("r01a-tune")
    _fake_tuning(tmp_path, monkeypatch, tune)
    lat = tmp_path / shells.lat_file("spacev-aker-0.6")
    lat.parent.mkdir(parents=True, exist_ok=True)
    lat.write_bytes(b"")
    f = tmp_path / common.tuning_file("spacev-aker-0.6", 0.01, "native_m16")
    f.write_text(json.dumps({"stage1": {"ef": 48}}))
    jobs = dict(shells.jobs("spacev", "spacev-aker-0.6", 0.01, 8))
    assert len(jobs) == 6        # 3 new arms x 2 seeds; the 10-ball arm is r01b's
    one = jobs["spacev-aker-0.6_all_s1"]
    for want in ("pool_dtype=native", "graph_m=16", "memory_accounting=bytes", "shell_scope=all", "seed=1", "core_ef1=48"):
        assert want in one
    assert not any(s.startswith("max_queries") for s in one)
    steps = shells.post("spacev", "spacev-aker-0.6", 0.01, 8)
    assert [s[0] for s in steps] == [f"spacev-aker-0.6_{a}_timed_s0" for a in ("balls10", "balls30", "balls100", "all")]
    assert all("--timing-every 10" in cmd and "--timing-compose" in cmd for _, cmd, *_ in steps)
    assert "--shell-scope all" in steps[3][1] and "--shell-balls 30" in steps[1][1]
    for name, cmd, *_ in steps:
        make_parser().parse_args(shlex.split(cmd.split("online_sim.py", 1)[1]))
    assert shells.post("spacev", "spacev-aker-0.99", 0.01, 8) == []
    for ds, cells_ in ((d, shells.cells(d)) for d in common.CELLS):
        for cell, budget in cells_:
            assert shells.variant(ds) in ("native_m16", "f32_m16")


def test_r03_arms_are_one_option_each_and_updates_use_the_exact_backend(monkeypatch, tmp_path):
    knobs = load_jobs("r03-knobs")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    expect = {"spacev": 44, "triviaqa": 44, "laion": 12, "medrag": 12}
    for dataset, n in expect.items():
        jobs = [j for cell, budget in knobs.cells(dataset) for j in knobs.jobs(dataset, cell, budget, 8)]
        assert len(jobs) == n
        for name, sets in jobs:
            cmd = common.run_command(sets)
            make_parser().parse_args(shlex.split(cmd.split("online_sim.py", 1)[1]))
            assert "shell_scope=all" in sets and "graph_m=16" in sets and "memory_accounting=bytes" in sets
            assert any(s.startswith("backend_file=") for s in sets) != ("_upd_" in name)
    jobs = dict(knobs.jobs("spacev", "spacev-aker-0.6", 0.01, 8))
    assert sum("_upd_" in n for n in jobs) == 2 * 2 * 5 and sum("_upd_" not in n for n in jobs) == 2 * 6
    assert "pool_dtype=native" in jobs["spacev-aker-0.6_linear_s0"] and "model=linear" in jobs["spacev-aker-0.6_linear_s0"]
    assert "schedule=burst" in jobs["spacev-aker-0.6_upd_burst_refill_center_s1"]
    assert "insert_check=center-hnsw" in jobs["spacev-aker-0.6_upd_burst_refill_center_s1"]
    assert not [n for n in dict(knobs.jobs("spacev", "spacev-aker-0.99", 0.01, 8)) if "_upd_" in n]


def test_r04_deep_list_runs_use_the_final_preset_and_menu_rule(monkeypatch, tmp_path):
    deep = load_jobs("r04-deeplist")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    expect = {"spacev": 4, "triviaqa": 10, "laion": 3, "medrag": 3}
    for dataset, n in expect.items():
        jobs = [j for cell, budget in deep.cells(dataset) for j in deep.jobs(dataset, cell, budget, 8)]
        assert len(jobs) == n
        for name, sets in jobs:
            cmd = common.run_command(sets)
            make_parser().parse_args(shlex.split(cmd.split("online_sim.py", 1)[1]))
            for want in ("--shell-balls 30", "--model logistic", "--min-neff 100.0", "--memory-accounting bytes", "--graph-m 16",
                         "--delete-rule refill", "--pool-dtype native"):
                assert want in cmd
    assert [deep.max_ball_k(r) for r in (50, 100, 128, 200, 500)] == [20, 50, 100, 100, 500]
    assert deep.r_values("spacev-aker-0.6") == [50, 100] and deep.r_values("rc-diffusiondb") == [50, 100, 128]


def test_r04b_controls_and_r05_validate(monkeypatch, tmp_path):
    ctl, val = load_jobs("r04b-controls"), load_jobs("r05-validate")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    for dataset, (n_ctl, n_val) in {"spacev": (4, 4), "triviaqa": (4, 4), "laion": (2, 2), "medrag": (2, 2)}.items():
        c = [j for cell, b in ctl.cells(dataset) for j in ctl.jobs(dataset, cell, b, 8)]
        v = [j for cell, b in val.cells(dataset) for j in val.jobs(dataset, cell, b, 8)]
        assert (len(c), len(v)) == (n_ctl, n_val)
        for name, sets in c + v:
            cmd = common.run_command(sets)
            make_parser().parse_args(shlex.split(cmd.split("online_sim.py", 1)[1]))
            assert "--shell-balls 30" in cmd and "--model logistic" in cmd and not any(s.startswith("max_queries") for s in sets)
    sets = dict(ctl.jobs("medrag", "medrag-ip-100k", 0.001, 8))
    assert "max_ball_k=50" in sets["medrag-ip-100k_R50_K50_s0"] and "max_ball_k=20" in sets["medrag-ip-100k_R128_K20_s0"]


def test_r05b_isolate(monkeypatch, tmp_path):
    iso = load_jobs("r05b-isolate")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    for dataset, n in {"spacev": 6, "laion": 6, "medrag": 6}.items():
        js = [j for cell, b in iso.cells(dataset) for j in iso.jobs(dataset, cell, b, 8)]
        assert len(js) == n
        for name, sets in js:
            cmd = common.run_command(sets)
            make_parser().parse_args(shlex.split(cmd.split("online_sim.py", 1)[1]))
    sets = dict(iso.jobs("medrag", "medrag-ip-100k", 0.001, 8))
    cmd = common.run_command(sets["medrag-ip-100k_linear_s0"])
    assert "--model linear" in cmd and "--min-neff 0" in cmd and "--shell-balls 30" in cmd
    assert "--model logistic" in common.run_command(sets["medrag-ip-100k_neff100_s0"])


def test_r05c_validate(monkeypatch, tmp_path):
    val = load_jobs("r05c-validate")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    js = [j for cell, b in val.cells("spacev") for j in val.jobs("spacev", cell, b, 8)]
    assert [n for n, _ in js] == ["spacev-aker-0.99_final_s0", "spacev-aker-0.99_final_s1"]
    cmd = common.run_command(js[0][1])
    assert "--model logistic" in cmd and "/r05c-validate/spacev/" in cmd


def test_r06_dynamic(monkeypatch, tmp_path):
    dyn = load_jobs("r06-dynamic")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    js = [j for cell, b in dyn.cells("spacev") for j in dyn.jobs("spacev", cell, b, 8)]
    assert len(js) == 8
    cmds = {name: common.run_command(sets) for name, sets in js}
    for cmd in cmds.values():
        make_parser().parse_args(shlex.split(cmd.split("online_sim.py", 1)[1]))
        assert "--model logistic" in cmd and "--shell-balls 30" in cmd
    c = cmds["spacev-aker-0.6_upd_burst_requery_center_s0"]
    assert "--delete-rule requery" in c and "--insert-check center-hnsw" in c and "--data-change shell" in c
    assert "--backend-file" not in c
    assert "--insert-check linear" in cmds["spacev-aker-0.6_upd_gradual_refill_linear_s0"]
    d = cmds["spacev-aker-0.6_drift_refit_after_stop_s0"]
    assert "--stream multishift" in d and "--refit after-stop" in d and "--backend-file" in d


def test_r06b_dynamic_is_seed_one(monkeypatch, tmp_path):
    dyn = load_jobs("r06b-dynamic")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    js = [j for cell, b in dyn.cells("spacev") for j in dyn.jobs("spacev", cell, b, 8)]
    assert len(js) == 8 and all(n.endswith("_s1") for n, _ in js)
    assert "--seed 1" in common.run_command(js[0][1]) and "/r06b-dynamic/spacev/" in common.run_command(js[0][1])


def test_r07_deeplist(monkeypatch, tmp_path):
    deep = load_jobs("r07-deeplist")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    counts = {}
    for dataset in ("spacev", "triviaqa", "laion", "medrag"):
        js = [j for cell, b in deep.cells(dataset) for j in deep.jobs(dataset, cell, b, 8)]
        counts[dataset] = len(js)
        for name, sets in js:
            cmd = common.run_command(sets)
            make_parser().parse_args(shlex.split(cmd.split("online_sim.py", 1)[1]))
            assert "--model logistic" in cmd
    assert counts == {"spacev": 4, "triviaqa": 10, "laion": 3, "medrag": 3}
    assert [deep.max_ball_k(r) for r in (50, 100, 128, 200, 500)] == [50, 50, 100, 100, 500]


def test_r07b_deeplist_is_seed_one(monkeypatch, tmp_path):
    deep = load_jobs("r07b-deeplist")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    js = [j for cell, b in deep.cells("triviaqa") for j in deep.jobs("triviaqa", cell, b, 8)]
    assert len(js) == 10 and all(n.endswith("_s1") for n, _ in js)
    cmd = common.run_command(js[0][1])
    assert "--seed 1" in cmd and "/r07b-deeplist/triviaqa/" in cmd


def test_r08_lancepq(monkeypatch, tmp_path):
    build, run = load_jobs("r08a-lancepq-build"), load_jobs("r08b-lancepq")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    steps = build.post("spacev", "spacev-aker-0.6", 0.01, 8)
    assert len(steps) == 1 and steps[0][0] == "lancepq_spacev" and "lance_pq.py --cell spacev-aker-0.6" in steps[0][1]
    assert build.jobs("spacev", "spacev-aker-0.6", 0.01, 8) == []
    counts = {}
    for dataset in ("spacev", "triviaqa", "laion", "medrag"):
        js = [j for cell, b in run.cells(dataset) for j in run.jobs(dataset, cell, b, 8)]
        counts[dataset] = len(js)
        for name, sets in js:
            cmd = common.run_command(sets)
            make_parser().parse_args(shlex.split(cmd.split("online_sim.py", 1)[1]))
            assert "-lance/lance.npz" in cmd and ("--R 50" in cmd or "--R 100" in cmd) and "--max-ball-k 50" in cmd and "--model logistic" in cmd
            assert ("--core-shell-code pq" in cmd and "-lancepq" in cmd and "--f 0.99" in cmd) == name.endswith("lancepq_s0")
    assert counts == {"spacev": 8, "triviaqa": 8, "laion": 4, "medrag": 4}


def test_r08d_runs_only_the_pq_arm(monkeypatch, tmp_path):
    build, run = load_jobs("r08c-lancepq-build"), load_jobs("r08d-lancepq")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    assert build.post("laion", "rc-diffusiondb", 0.01, 8)[0][0] == "lancepq_rc-diffusiondb"
    js = [j for cell, b in run.cells("medrag") for j in run.jobs("medrag", cell, b, 8)]
    assert [n for n, _ in js] == ["medrag-ip-100k_R50_lancepq_s0", "medrag-ip-100k_R100_lancepq_s0"]
    cmd = common.run_command(js[0][1])
    assert "--core-shell-code pq" in cmd and "medrag-ip-100k-lancepq" in cmd and "/r08d-lancepq/" in cmd


def test_r08e_is_seed_one_with_both_arms(monkeypatch, tmp_path):
    run = load_jobs("r08e-lancepq-seed1")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    js = [j for cell, b in run.cells("laion") for j in run.jobs("laion", cell, b, 8)]
    assert [n for n, _ in js] == [f"rc-diffusiondb_R{r}_{a}_s1" for r in (50, 100) for a in ("own4", "lancepq")]
    cmd = common.run_command(dict(js)["rc-diffusiondb_R50_lancepq_s1"])
    assert "--seed 1" in cmd and "rc-diffusiondb-lancepq" in cmd and "/r08e-lancepq-seed1/" in cmd


def test_r09_diskannpq_arms(monkeypatch, tmp_path):
    run = load_jobs("r09-diskannpq")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    js = [j for cell, b in run.cells("spacev") for j in run.jobs("spacev", cell, b, 8)]
    assert [n for n, _ in js][:2] == ["spacev-aker-0.6_R100_pq_s0", "spacev-aker-0.6_R100_pq_s1"]
    cmd = common.run_command(js[1][1])
    assert "--core-shell-code pq" in cmd and "backends/spacev10m/diskann" in cmd and "--seed 1" in cmd
    assert "--R 100" in cmd and "--max-ball-k 50" in cmd and "--f 0.99" in cmd and "/r09-diskannpq/" in cmd
    tq = run.jobs("triviaqa", "triviaqa-ip-0.99", 0.01, 8)
    assert "index_study/aker_tqa/index" in common.run_command(tq[0][1])


def test_r08f_qvcache_det_only_on_laion():
    run = load_jobs("r08f-qvcache-det")
    assert run.cells("spacev") == [] and run.cells("laion")[0][0] == "rc-diffusiondb"
    name, cmd, marker, keep = run.post("laion", "rc-diffusiondb", 0.01, 8)[0]
    assert name == "qvcache_det" and "build.sh" in cmd and "check_determinism.py" in cmd and marker in cmd


def test_r10_seed2_arms(monkeypatch, tmp_path):
    run = load_jobs("r10-seed2")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    assert run.cells("spacev") == [] and [c for c, _ in run.cells("triviaqa")] == ["triviaqa-ip-0.99"]
    js = dict(run.jobs("triviaqa", "triviaqa-ip-0.99", 0.01, 8))
    own, pq = common.run_command(js["triviaqa-ip-0.99_R100_own_s2"]), common.run_command(js["triviaqa-ip-0.99_R100_pq_s2"])
    assert "--core-shell-code sq" in own and "--f 0.85" in own and "--seed 2" in own
    assert "--core-shell-code pq" in pq and "--f 0.99" in pq and "index_study/aker_tqa/index" in pq


def test_r11_allshells_timed_arms(monkeypatch, tmp_path):
    run = load_jobs("r11-allshells")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    assert run.cells("medrag") == [] and [c for c, _ in run.cells("spacev")] == ["spacev-aker-0.6"]
    monkeypatch.setattr(common, "REPO", tmp_path)
    lat = tmp_path / run.lat_file("rc-diffusiondb")
    lat.parent.mkdir(parents=True)
    lat.write_bytes(b"")
    steps = run.post("laion", "rc-diffusiondb", 0.01, 8)
    assert [s[0] for s in steps] == ["rc-diffusiondb_balls30_timed_s0", "rc-diffusiondb_all_timed_s0"]
    assert "--shell-scope all" in steps[1][1] and "--shell-balls 30" in steps[0][1] and "--timing-compose" in steps[0][1]
    assert "--core-shell-code pq" in steps[1][1]


def test_r12_indexed_arms(monkeypatch, tmp_path):
    run = load_jobs("r12-indexed")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    assert run.cells("triviaqa") == []
    monkeypatch.setattr(common, "REPO", tmp_path)
    lat = tmp_path / run.lat_file("medrag-ip-100k")
    lat.parent.mkdir(parents=True)
    lat.write_bytes(b"")
    steps = run.post("medrag", "medrag-ip-100k", 0.001, 8)
    assert [s[0] for s in steps] == ["medrag-ip-100k_balls30_timed_s0", "medrag-ip-100k_indexed_timed_s0"]
    assert "--shell-scope indexed" in steps[1][1] and "--core-shell-code pq" in steps[1][1] and "--timing-compose" in steps[1][1]


def test_r13_scanfrac_arms(monkeypatch, tmp_path):
    run = load_jobs("r13-scanfrac")
    _fake_tuning(tmp_path, monkeypatch, load_jobs("r01a-tune"))
    assert run.cells("spacev") == [] and run.cells("medrag") == []
    monkeypatch.setattr(common, "REPO", tmp_path)
    lat = tmp_path / run.lat_file("rc-diffusiondb")
    lat.parent.mkdir(parents=True)
    lat.write_bytes(b"")
    steps = run.post("laion", "rc-diffusiondb", 0.01, 8)
    assert [s[0] for s in steps] == ["rc-diffusiondb_scan05_timed_s0", "rc-diffusiondb_scan10_timed_s0"]
    assert "--shell-scan-frac 0.05" in steps[0][1] and "--shell-scope all" in steps[1][1] and "--timing-compose" in steps[0][1]


def test_dry_trim_keeps_first_cell_and_one_job_per_kind():
    cells = [("c1", 0.01), ("c2", 0.01)]
    jobs = {"c1": [("c1_pq_s0", ["a"]), ("c1_pq_s1", ["b"]), ("c1_own_s0", ["c"])]}
    got_cells, got = common.dry_trim(cells, lambda cell, budget: jobs[cell])
    assert got_cells == [("c1", 0.01)] and [n for n, _ in got] == ["c1_pq_s0", "c1_own_s0"]
    assert common.job_kind("c1", "c1_R100_pq_s2") == "R100_pq"


def test_a_round_refuses_to_start_without_a_results_bucket(monkeypatch):
    monkeypatch.setattr(common, "S3", None)
    try:
        common.main("p01e-latency", "spacev")
    except SystemExit as e:
        assert "RECAL_BUCKET" in str(e)
    else:
        raise AssertionError("main ran without a bucket")


@pytest.mark.real_tuning
def test_missing_tuning_file_stops_a_variant_job_only(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    cell, budget = common.CELLS["spacev"]
    try:
        common.base_sets(cell, budget, "out", None, 1, variant="native_m16")
    except SystemExit as e:
        assert "no tuned ef1" in str(e)
    else:
        raise AssertionError("a variant job ran without its tuning file")
    with pytest.raises(SystemExit, match="no tuned ef1"):
        common.base_sets(cell, budget, "out", None, 1)
    assert any(s.startswith("core_ef1=") for s in common.base_sets(cell, budget, "out", None, 1, design_ef1=True))


def load_round(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"jobs_{name}", common.REPO / "scripts" / "rounds" / name / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rounds_without_tuning_files_build_their_jobs(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    e01 = load_round("e01-tune-budgets")
    cell, budget = e01.cells("spacev")[0]
    assert e01.jobs("spacev", cell, budget, 4) is not None


@pytest.mark.real_tuning
def test_scale_prefixes_use_the_search_list_tuned_for_the_10m_cell(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", False)
    p17 = load_round("p17a-scale-ours")
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RES", "res")
    c, b = [x for x in p17.cells("spacev") if x[0] == "spacev-aker-0.99-n30000000" and x[1] == 0.1][0]
    with pytest.raises(SystemExit, match="no tuned ef1"):
        p17.jobs("spacev", c, b, 4)
    f = tmp_path / common.tuning_file("spacev-aker-0.99", 0.1, "native_m16")
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"stage1": {"ef": 128}}))
    (name, sets), = p17.jobs("spacev", c, b, 4)
    assert "core_ef1=128" in sets and "budget=0.1" in sets


def test_second_round_is_refused_while_the_lock_is_held(tmp_path):
    import pytest
    path = str(tmp_path / "round.lock")
    first = common.hold_round_lock(path)
    with pytest.raises(SystemExit):
        common.hold_round_lock(path)
    first.close()
    common.hold_round_lock(path).close()


def test_second_triviaqa_instance_gets_its_own_s3_folder_and_a_merge(monkeypatch, tmp_path):
    import publish
    import merge_results

    src = tmp_path / "p99-x"
    src.mkdir()
    (src / "triviaqa.sh").write_text("#!/bin/bash\nexec run.py p99-x triviaqa\n")
    text = publish.instance_script(src, "triviaqa2", "untimed")
    assert "RECAL_S3_LABEL=triviaqa2" in text and "RECAL_OWN_LATENCY=1" in text and "RECAL_STEPS=untimed" in text
    assert text.startswith("#!/bin/bash\n") and text.endswith("exec run.py p99-x triviaqa\n")
    assert "RECAL_S3_LABEL" not in publish.instance_script(src, "triviaqa")
    monkeypatch.setattr(common, "S3", "s3://b/runs/final")
    monkeypatch.setattr(common, "S3_LABEL", "triviaqa2")
    assert common.s3_dir("p04-qvcache", "triviaqa") == "s3://b/runs/final/p04-qvcache/triviaqa2"
    root = tmp_path / "p04-qvcache"
    for label, step in (("triviaqa", "a_final"), ("triviaqa2", "b_final")):
        (root / label / step).mkdir(parents=True)
        (root / label / step / "f.json").write_text(label)
    assert merge_results.merge(root, ["triviaqa", "triviaqa2"], tmp_path / "out") == 2
    assert (tmp_path / "out" / "b_final" / "f.json").read_text() == "triviaqa2"
    (root / "triviaqa2" / "a_final").mkdir()
    (root / "triviaqa2" / "a_final" / "f.json").write_text("other")
    with pytest.raises(SystemExit):
        merge_results.merge(root, ["triviaqa", "triviaqa2"], tmp_path / "out2")


def _step(root, label, name, files):
    d = root / label / name
    d.mkdir(parents=True, exist_ok=True)
    for fname, text in files.items():
        (d / fname).write_text(text)


BOOK = {"DONE": "rc 0", "log.txt": "skipped: x exists", "job.json": '{"skipped": true}'}


def test_merge_skipped_and_copied_steps(tmp_path):
    import merge_results

    root = tmp_path / "p04-qvcache"
    # skipped on one instance (marker, log, DONE), run on the other
    _step(root, "triviaqa2", "c_final", {"final.json": "{}", **BOOK})
    _step(root, "triviaqa-laion", "c_final", {"final.json": '{"setting": 1}', "runs.json": "r", **BOOK})
    # built on every instance, nothing but bookkeeping
    for label in ("triviaqa2", "triviaqa-laion"):
        _step(root, label, "build_qvcache", BOOK)
    # one-file copy of a four-file folder
    _step(root, "triviaqa-medrag", "c_final", {"final.json": '{"setting": 1}'})
    out = tmp_path / "out"
    assert merge_results.merge(root, ["triviaqa2", "triviaqa-laion", "triviaqa-medrag"], out) == 2
    assert (out / "c_final" / "runs.json").exists()
    out2 = tmp_path / "out2"
    assert merge_results.merge(root, ["triviaqa-medrag", "triviaqa-laion"], out2) == 2
    assert (out2 / "c_final" / "runs.json").exists()


def test_merge_rejects_different_results(tmp_path):
    import merge_results

    root = tmp_path / "p04-qvcache"
    _step(root, "a", "x_final", {"final.json": '{"setting": 1}', **BOOK})
    _step(root, "b", "x_final", {"final.json": '{"setting": 2}', **BOOK})
    with pytest.raises(SystemExit):
        merge_results.merge(root, ["a", "b"], tmp_path / "out")

