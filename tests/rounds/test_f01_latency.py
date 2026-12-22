"""p01e-latency and p06b-replay: step names, commands, expected outputs, dry mode."""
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
sys.path.insert(0, str(REPO / "scripts" / "rounds" / "p01e-latency"))

import common
from simulations.approximate_hits.online_sim import make_parser


def load(rnd):
    spec = importlib.util.spec_from_file_location("jobs", REPO / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def f01(monkeypatch, tmp_path):
    mod = load("p01e-latency")
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    for dataset in common.CELLS:
        for cell, b in mod.cells(dataset):
            f = tmp_path / common.tuning_file(cell, b, mod.DEEP.variant(dataset))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"stage1": {"ef": 16 * (1 + int(b * 100))}}))
    return mod


def parse(cmd):
    tokens = shlex.split(cmd)
    return make_parser().parse_args(tokens[[i for i, t in enumerate(tokens) if t.endswith("online_sim.py")][0] + 1:])


def test_cells_cover_the_plan_budgets():
    mod = load("p01e-latency")
    got = {d: sorted({b for c, b in mod.cells(d)}) for d in common.CELLS}
    assert got["spacev"] == [0.01, 0.1] and got["triviaqa"] == [0.01, 0.1]
    assert got["laion"] == [0.003, 0.01, 0.03, 0.1] and got["medrag"] == [0.0003, 0.001, 0.003]
    assert 1.0 not in sum(got.values(), [])
    assert [mod.decision(d, c) for d in common.CELLS for c, _ in mod.CELLS[d]] == [0.01, 0.01, 0.01, 0.01, 0.01, 0.001]


def test_steps_and_expected_files_match(f01):
    for dataset in ("spacev", "laion", "medrag"):
        cell, budget = f01.cells(dataset)[0]
        steps = f01.post(dataset, cell, budget, 8)
        names = [s[0] for s in steps]
        assert len(set(names)) == len(names)
        expected_dirs = {e.split("/")[0] for e in f01.expected(dataset, cell, budget)}
        markers = {Path(s[2]).relative_to(f01.root(dataset)).parts[0] for s in steps}
        assert expected_dirs <= markers


def test_phi_sweep_only_at_decision_budget(f01):
    steps = f01.post("laion", "rc-diffusiondb", 0.01, 8)
    names = [s[0] for s in steps]
    for p in ("0.25", "0.5", "0.75"):
        assert f"rc-diffusiondb_b0.01_phi{p}_ours" in names
    other = [s[0] for s in f01.post("laion", "rc-diffusiondb", 0.03, 8)]
    assert not any("phi" in n for n in other) and "rc-diffusiondb_replay_ours" not in other
    last = [s[0] for s in f01.post("laion", "rc-diffusiondb", 0.1, 8)]
    assert "rc-diffusiondb_replay_ours" in last


def test_ours_commands_parse_and_compose_the_right_latency(f01):
    steps = {s[0]: s for s in f01.post("medrag", "medrag-ip-100k", 0.001, 8)}
    a = parse(steps["medrag-ip-100k_b0.001_ours"][1])
    assert a.budget == 0.001 and a.timing_every == 1 and a.log_served and a.seed == 0 and a.R == 100 and a.max_ball_k == 50
    assert a.timing_compose.endswith("medrag-ip-100k_base/backend_deep_lat.npy") and a.core_shell_code == "pq"
    b = parse(steps["medrag-ip-100k_b0.001_phi0.5_ours"][1])
    assert abs(b.budget - 0.0005) < 1e-12 and b.timing_compose.endswith("medrag-ip-100k_b0.001_phi0.5_node/backend_deep_lat.npy")
    assert a.timing_compose_every == 50 and b.timing_compose_every == 50


def test_replay_commands(f01):
    steps = {s[0]: s for s in f01.post("spacev", "spacev-aker-0.6", 0.1, 8)}
    assert "--arm ours@0.01=" in steps["spacev-aker-0.6_replay_ours"][1] and "--arm ours@0.1=" in steps["spacev-aker-0.6_replay_ours"][1]
    cmd = steps["spacev-aker-0.6_replay_ours"][1]
    assert "--node-budget 0.01" in cmd and "--node-budget 0.1" in cmd and "--arm none" in cmd
    assert not any(n.endswith("_replay_node") for n in steps)


def test_dry_mode_one_cell_with_one_phi(f01, monkeypatch):
    monkeypatch.setattr(common, "DRY", True)
    cell, budget = common.dry_trim(f01.cells("laion"), lambda c, b: [])[0][0]
    steps = f01.post("laion", cell, budget, 8)
    names = [s[0] for s in steps]
    assert sum("phi" in n for n in names) == 3 and "rc-diffusiondb_replay_ours" in names
    assert all("ours@0.03" not in s[1] for s in steps)
    assert a_max_queries(steps) == common.DRY_QUERIES


def a_max_queries(steps):
    return parse(next(s[1] for s in steps if s[0].endswith("_b0.01_ours"))).max_queries


def test_f01b_manifest_and_stand_ins(f01, monkeypatch, tmp_path):
    b = load("p06b-replay")
    with pytest.raises(SystemExit):
        b.post("medrag", "medrag-ip-100k", 0.003, 8)
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({f"medrag-ip-100k@{x:g}": {a: f"/x/{a}_{x:g}.json" for a in b.ARMS} for x in (0.001, 0.0003, 0.003)}))
    monkeypatch.setenv("RECAL_BASELINE_ARMS", str(manifest))
    (name, cmd, marker, keep), = b.post("medrag", "medrag-ip-100k", 0.003, 8)
    assert name == "medrag-ip-100k_replay_all" and "--arm qvcache@0.003=/x/qvcache_0.003.json" in cmd and "0.0003" not in cmd and "--arm none" in cmd
    assert "--check " in cmd and "medrag-ip-100k_nodes_check/nodes_check.json" in cmd
    assert b.post("medrag", "medrag-ip-100k", 0.001, 8) == []
    monkeypatch.setattr(common, "DRY", True)
    monkeypatch.delenv("RECAL_BASELINE_ARMS")
    (_, cmd, _, _), = b.post("medrag", "medrag-ip-100k", 0.001, 8)
    assert "--arm aker@0.001=" in cmd and "ours@0.001=" in cmd


def test_driver_node_count_adds_the_nodes_of_the_remaining_memory(monkeypatch):
    import driver
    monkeypatch.setattr(driver, "memory", lambda cell, budget: (budget * 1000000.0, 100.0, 5000))
    assert driver.node_count("c", 0.01, 0.0) == 5000 + 100
    assert driver.node_count("c", 0.01, 0.6) == 5000 + 40
    assert driver.node_count("c", 0.01, 1.0) == 5000


def test_summary_tables_and_flags(tmp_path, capsys):
    import numpy as np
    import summary

    def point(name, ms, qps):
        d = tmp_path / name
        d.mkdir()
        (d / "DONE").write_text("rc 0\n")
        (d / "backend_s50.json").write_text(json.dumps({"backend": {"mean_ms": ms}}))
        (d / "throughput.json").write_text(json.dumps({"runs": [{"threads": 1, "qps": 1.0}, {"threads": 16, "qps": qps}]}))

    def ours(name, ms, hit):
        d = tmp_path / name
        d.mkdir()
        (d / "DONE").write_text("rc 0\n")
        (d / "ogreedy.json").write_text(json.dumps({"timing": {"lat_ms": [ms] * 4, "hit": [True] * int(4 * hit) + [False] * (4 - int(4 * hit))}}))

    def replay(name, arms):
        d = tmp_path / name
        d.mkdir()
        (d / "DONE").write_text("rc 0\n")
        (d / "replay.json").write_text(json.dumps(arms))

    point("c_base", 10.0, 100.0)
    point("c_b0.01_node", 9.0, 105.0)
    ours("c_b0.01_ours", 5.0, 0.5)
    replay("c_replay_ours", [{"arm": "none", "qps": 100.0}, {"arm": "node@0.01", "qps": 104.0},
                             {"arm": "ours@0.01", "qps": 190.0, "io": {"device_gb": 1.0, "backend_share": 0.8}}])
    point("c_b0.01_phi0.5_node", 9.5, 102.0)
    ours("c_b0.01_phi0.5_ours", 6.0, 0.4)
    replay("c_b0.01_phi0.5_replay", [{"arm": "none", "qps": 101.0}, {"arm": "ours_phi0.5", "qps": 150.0}])
    flags = summary.cell_tables(tmp_path)
    out = capsys.readouterr().out
    assert "0.01 | 1.111 | 1.050 | 2.000 | 1.900 | 0.500 | 1.040" in out
    assert "0.5 | 1.667 | 1.500" in out
    assert flags == ["backend_share < 0.9: c_replay_ours arm ours@0.01"]


def test_node_bytes_charges_vector_neighbors_and_map_entries(tmp_path):
    import struct
    from simulations.approximate_hits.node_bytes import max_degree_of, node_bytes
    assert node_bytes(100, 1, 64) == 104 + 260 + 40
    assert node_bytes(768, 4, 64) == 3072 + 260 + 40
    head = struct.pack("<ii", 9, 1) + struct.pack("<QQQQQ", 10, 100, 0, 100 + 4 * 65, 1)
    (tmp_path / "ann_disk.index").write_bytes(head.ljust(4096, b"\0"))
    assert max_degree_of(tmp_path, 100, 1) == 64


def stop_rule_tree(tmp_path, node_ms=5.0, ours_ms=8.0, arms=None, done=True):
    def folder(name, files):
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        for f, content in files.items():
            (d / f).write_text(json.dumps(content))
        if done:
            (d / "DONE").write_text("rc 0\n")

    folder("c_base", {"backend_s50.json": {"backend": {"mean_ms": 10.0}}})
    folder("c_b0.01_node", {"backend_s50.json": {"backend": {"mean_ms": node_ms}}})
    folder("c_b0.01_ours", {"ogreedy.json": {"timing": {"lat_ms": [ours_ms], "hit": [1.0]}}})
    arms = arms if arms is not None else [{"arm": "none", "qps": 100.0}, {"arm": "node@0.01", "qps": 120.0},
                                          {"arm": "ours@0.01", "qps": 150.0}]
    folder("c_replay_ours", {"replay.json": arms})


def test_stop_rule_step_and_check(f01, tmp_path):
    import summary
    steps = f01.post("medrag", "medrag-ip-100k", 0.003, 8)
    last = steps[-1]
    assert last[0] == "medrag-ip-100k_stop_rule" and "--stop-rule medrag-ip-100k 0.001 " in last[1]
    assert f"medrag-ip-100k_stop_rule/stop.json" in f01.expected("medrag", "medrag-ip-100k", 0.003)
    stop_rule_tree(tmp_path)
    res = summary.write_stop_rule(tmp_path, "c", 0.01, tmp_path / "s" / "stop.json")
    assert res["stop"] is True and res["status"] == "complete"
    assert json.loads((tmp_path / "s" / "stop.json").read_text())["node_lat_x"] == 2.0
    stop_rule_tree(tmp_path, ours_ms=2.0)
    res = summary.decision_check(tmp_path, "c", 0.01)
    assert res["stop"] is False and res["node_qps_x"] == 1.2 and res["ours_qps_x"] == 1.5


def test_stop_rule_uses_the_throughput_or_branch(tmp_path):
    import summary
    arms = [{"arm": "none", "qps": 100.0}, {"arm": "node@0.01", "qps": 160.0}, {"arm": "ours@0.01", "qps": 150.0}]
    stop_rule_tree(tmp_path, node_ms=9.0, ours_ms=2.0, arms=arms)
    assert summary.decision_check(tmp_path, "c", 0.01)["stop"] is True


@pytest.mark.parametrize("drop", ["c_base", "c_b0.01_node", "c_b0.01_ours", "c_replay_ours"])
def test_stop_rule_fails_loudly_when_a_step_is_missing(tmp_path, capsys, drop):
    import shutil
    import summary
    stop_rule_tree(tmp_path)
    shutil.rmtree(tmp_path / drop)
    out = tmp_path / "s" / "stop.json"
    assert summary.main(["--stop-rule", "c", "0.01", str(out), str(tmp_path)]) != 0
    rec = json.loads(out.read_text())
    assert rec["status"] == "incomplete" and rec["stop"] is None and rec["missing"]
    assert "INCOMPLETE" in capsys.readouterr().err


def test_stop_rule_fails_when_a_step_failed_or_an_arm_is_absent(tmp_path):
    import summary
    stop_rule_tree(tmp_path)
    (tmp_path / "c_b0.01_node" / "DONE").unlink()
    (tmp_path / "c_b0.01_node" / "FAILED").write_text("rc 1\n")
    assert "step_c_b0.01_node" in summary.decision_check(tmp_path, "c", 0.01)["missing"]
    stop_rule_tree(tmp_path, arms=[{"arm": "none", "qps": 100.0}, {"arm": "ours@0.01", "qps": 150.0}])
    (tmp_path / "c_b0.01_node" / "DONE").write_text("rc 0\n")
    assert summary.decision_check(tmp_path, "c", 0.01)["missing"] == ["node_qps"]


def test_node_cache_message_parser():
    from simulations.approximate_hits.node_cache_check import parse_loaded
    assert parse_loaded("Loading index\nCaching 1,234 nodes from sample queries\ndone") == 1234
    assert parse_loaded("node cache: 99 nodes cached\n") == 99
    assert parse_loaded("cache list size 42\n") == 42
    assert parse_loaded("Loading PQ\nno such line\n") is None


def _check_args(tmp_path):
    from types import SimpleNamespace
    return SimpleNamespace(cell="c", budget_list=[0.01, 0.1], phi_budget=0.01, phi_list=[0.4], out=str(tmp_path / "nc" / "nodes_check.json"))


def _fake_counts(monkeypatch, driver, cap_by_sample):
    monkeypatch.setattr(driver, "SAMPLE", 5000)
    monkeypatch.setattr(driver, "node_count", lambda cell, b, phi: 100 if b is None else int(1000 * b * 100 * (1 - (phi or 0.0)) + 100))
    monkeypatch.setattr(driver, "link_dir", lambda cell, sample: sample)
    monkeypatch.setattr(driver, "probe", lambda index, n: {"requested": n, "loaded": min(n, cap_by_sample[index]),
                                                          "estimated_loaded": float(min(n, cap_by_sample[index]))})


def test_node_check_raises_the_sample_until_every_count_loads(monkeypatch, tmp_path):
    import driver
    _fake_counts(monkeypatch, driver, {5000: 500, 20000: 12000, 80000: 10 ** 9, 0: 10 ** 9})
    driver.check(_check_args(tmp_path))
    rec = json.loads((tmp_path / "nc" / "nodes_check.json").read_text())
    assert rec["sample"] == 20000 and all(c["loaded"] == c["requested"] for c in rec["checks"])
    assert [c["requested"] for c in rec["checks"]] == sorted(c["requested"] for c in rec["checks"])
    assert rec["measurement"]["estimated_loaded"] == rec["measurement"]["requested"]
    assert [c["measured"] for c in rec["checks"]].count(True) == 1
    path = tmp_path / "nc" / "nodes_check.json"
    assert driver.verified(path, 1100)[1:] == (20000, 1100)


def test_node_check_fails_when_no_sample_loads_the_requested_count(monkeypatch, tmp_path):
    import driver
    _fake_counts(monkeypatch, driver, {5000: 500, 20000: 500, 80000: 500, 0: 500})
    with pytest.raises(SystemExit):
        driver.check(_check_args(tmp_path))
    rec = json.loads((tmp_path / "nc" / "nodes_check.json").read_text())
    assert any(c["loaded"] != c["requested"] for c in rec["checks"])
    with pytest.raises(SystemExit):
        driver.verified(tmp_path / "nc" / "nodes_check.json", 10100)
    with pytest.raises(SystemExit):
        driver.verified(tmp_path / "absent.json", 100)


def test_check_step_comes_first_and_every_point_names_it(f01):
    steps = f01.post("laion", "rc-diffusiondb", 0.01, 8)
    assert steps[0][0] == "rc-diffusiondb_nodes_check"
    assert "--budget-list 0.01 0.003 0.03 0.1" in steps[0][1] and "--phi-budget 0.01 --phi-list 0.25 0.5 0.75" in steps[0][1]
    for name, cmd, _, _ in steps[1:]:
        if " point " in cmd or " replay " in cmd:
            assert "--check" in cmd and "nodes_check.json" in cmd
    assert "rc-diffusiondb_nodes_check/nodes_check.json" in f01.expected("laion", "rc-diffusiondb", 0.01)


@pytest.mark.real_tuning
def test_ours_runs_use_the_ef1_tuned_for_their_budget(f01):
    steps = {s[0]: s for s in f01.post("laion", "rc-diffusiondb", 0.03, 8)}
    a = parse(steps["rc-diffusiondb_b0.03_ours"][1])
    assert a.budget == 0.03 and a.core_ef1 == 16 * (1 + 3)
    dec = {s[0]: s for s in f01.post("laion", "rc-diffusiondb", 0.01, 8)}
    assert parse(dec["rc-diffusiondb_b0.01_ours"][1]).core_ef1 == 32
    phi = parse(dec["rc-diffusiondb_b0.01_phi0.5_ours"][1])
    assert phi.budget == 0.005 and phi.core_ef1 == 32


@pytest.mark.real_tuning
def test_f01_stops_when_a_budgets_tuning_is_missing(f01, tmp_path):
    (tmp_path / common.tuning_file("rc-diffusiondb", 0.03, f01.DEEP.variant("laion"))).unlink()
    with pytest.raises(SystemExit):
        f01.post("laion", "rc-diffusiondb", 0.03, 8)


def test_dry_run_composes_with_the_dry_sampling_spacing(f01, monkeypatch):
    monkeypatch.setattr(common, "DRY", True)
    steps = {s[0]: s for s in f01.post("medrag", "medrag-ip-100k", 0.001, 8)}
    assert parse(steps["medrag-ip-100k_b0.001_ours"][1]).timing_compose_every == 500


def test_compose_indexing_takes_the_entry_of_the_requests_block():
    from types import SimpleNamespace
    import numpy as np
    from simulations.approximate_hits.online_sim import Sim
    sim = SimpleNamespace(timing={"compose": np.array([1.0, 2.0, 3.0]), "compose_every": 50})
    ms = lambda pos: Sim._compose_ms(sim, pos)
    assert (ms(0), ms(49), ms(50), ms(149)) == (1.0, 1.0, 2.0, 3.0)
    assert ms(150) == 2.0 and ms(10 ** 6) == 2.0


def test_miss_fetch_step_and_record(f01, tmp_path):
    import numpy as np
    import summary
    steps = {s[0]: s for s in f01.post("medrag", "medrag-ip-100k", 0.003, 8)}
    assert "--miss-fetch medrag-ip-100k " in steps["medrag-ip-100k_miss_fetch"][1]
    assert "medrag-ip-100k_miss_fetch/miss_fetch.json" in f01.expected("medrag", "medrag-ip-100k", 0.003)
    base = tmp_path / "c_base"
    base.mkdir()
    out = tmp_path / "mf" / "miss_fetch.json"
    assert summary.main(["--miss-fetch", "c", str(out), str(tmp_path)]) == 1 and not out.exists()
    (base / "backend_s50.json").write_text(json.dumps({"backend": {"mean_ms": 5.0},
                                                        "deep": {"k": 100, "complexity": 100, "mean_ms": 6.0}}))
    assert summary.main(["--miss-fetch", "c", str(out), str(tmp_path)]) == 1
    np.save(base / "backend_deep_lat.npy", np.ones(3))
    assert summary.main(["--miss-fetch", "c", str(out), str(tmp_path)]) == 0
    rec = json.loads(out.read_text())
    assert rec["rule"] == "background" and rec["applied"] == "sync" and rec["deep_ms"] == 6.0
    (base / "backend_s50.json").write_text(json.dumps({"backend": {"mean_ms": 7.0},
                                                        "deep": {"k": 100, "complexity": 100, "mean_ms": 6.0}}))
    summary.main(["--miss-fetch", "c", str(out), str(tmp_path)])
    assert json.loads(out.read_text())["rule"] == "sync"


def test_post_runs_the_base_point_once_per_cell(f01):
    for dataset in ("spacev", "triviaqa", "laion", "medrag"):
        for cell, budgets in f01.CELLS[dataset]:
            names = [s[0] for b in budgets for s in f01.post(dataset, cell, b, 4)]
            assert names.count(f"{cell}_base") == 1


def test_ours_step_is_pinned_to_the_recal_block(f01):
    dataset = "spacev"
    cell, b = f01.cells(dataset)[0]
    name, cmd, _, _ = f01.ours_step(dataset, "x", cell, b, "lat.json", 16, b)
    assert f"taskset -c {f01.common.block_spec('recal')} " in cmd
    assert "--core-threads 4" in cmd


def test_f01b_manifest_is_derived_from_f07_outputs(f01, monkeypatch, tmp_path):
    b = load("p06b-replay")
    import baseline_settings as bs

    monkeypatch.setattr(common, "RES", str(tmp_path / "res"))
    dataset = "medrag"
    cell, _ = b.cells(dataset)[0]
    budget = b.F01.budgets(dataset, cell)[0]
    f07 = b._load(common.aker_timed_run(dataset))
    for mode in ("aker", "prox"):
        f = f07.out_dir(dataset, cell, budget, bs.T0, 10, mode) / "aker.json"
        f.parent.mkdir(parents=True)
        f.write_text("{}")
    d = bs.qv_cell_dir(cell, budget)
    (d / "runs").mkdir(parents=True)
    (d / "final.json").write_text(json.dumps({"setting": "s1", "meets_target_fresh": True}))
    (d / "runs" / "timed_s1.json").write_text("{}")
    got = b.derive_table(dataset)[f"{cell}@{budget:g}"]
    assert set(got) == set(b.ARMS)
    assert got["qvcache"].endswith("timed_s1.json")
    (d / "runs" / "timed_s1.json").unlink()
    assert "qvcache" not in b.derive_table(dataset)[f"{cell}@{budget:g}"]
    (d / "runs" / "timed_s1.json").write_text("{}")
    (d / "final.json").write_text(json.dumps({"setting": "s1", "meets_target_fresh": False}))
    assert "qvcache" not in b.derive_table(dataset)[f"{cell}@{budget:g}"]
    assert b.qvcache_unmet(cell, budget)


def test_round_stops_after_a_failed_step(monkeypatch, tmp_path):
    assert load("p01e-latency").STOP_ON_FAILURE is True
    rnd = tmp_path / "scripts" / "rounds" / "x01-stop"
    rnd.mkdir(parents=True)
    (rnd / "jobs.py").write_text(
        "STOP_ON_FAILURE = True\n"
        "def cells(dataset):\n    return [('c', 1), ('c', 2)]\n"
        "def jobs(dataset, cell, budget, threads):\n    return []\n"
        "def post(dataset, cell, budget, threads):\n    return [(f'a{budget}', 'x', 'm', []), (f'b{budget}', 'x', 'm', [])]\n")
    ran = []
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(common, "DRY", True)
    monkeypatch.setattr(common, "ensure_packages", lambda: None)
    monkeypatch.setattr(common, "ensure_core", lambda: None)
    monkeypatch.setattr(common, "sync", lambda *a, **k: None)
    monkeypatch.setattr(common, "job_kind", lambda cell, name: name)
    monkeypatch.setattr(common, "run_post", lambda r, d, name, *a: ran.append(name) or (name, "failed rc 1" if name == "a1" else "ok"))
    assert common.main("x01-stop", "spacev") == 1
    assert ran == ["a1"]


def test_own_latency_steps_only_with_the_switch(monkeypatch, tmp_path):
    monkeypatch.delenv("RECAL_OWN_LATENCY", raising=False)
    assert common.own_latency_steps("triviaqa-ip-0.6") == []
    monkeypatch.setenv("RECAL_OWN_LATENCY", "1")
    check, latency = common.own_latency_steps("triviaqa-ip-0.6")
    assert "driver.py check --cell triviaqa-ip-0.6" in check[1] and "driver.py latency" in latency[1]
    assert latency[2].endswith(f"timing_v6/triviaqa-ip-0.6/{common.LATENCY_PROVENANCE}")


def test_latency_file_must_be_measured_on_this_host(monkeypatch, tmp_path):
    import socket

    monkeypatch.setattr(common, "REPO", tmp_path)
    lat = tmp_path / "res" / "timing_v6" / "c" / "backend_s50_lat.npy"
    lat.parent.mkdir(parents=True)
    monkeypatch.delenv("RECAL_OWN_LATENCY", raising=False)
    common.require_own_latency(str(lat))
    monkeypatch.setenv("RECAL_OWN_LATENCY", "1")
    with pytest.raises(SystemExit, match="no record"):
        common.require_own_latency(str(lat))
    mark = lat.parent / common.LATENCY_PROVENANCE
    mark.write_text(json.dumps({"host": "elsewhere"}))
    with pytest.raises(SystemExit, match="elsewhere"):
        common.require_own_latency(str(lat))
    mark.write_text(json.dumps({"host": socket.gethostname()}))
    common.require_own_latency(str(lat))
