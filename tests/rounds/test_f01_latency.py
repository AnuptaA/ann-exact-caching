"""f01-latency and f01b-replay: step names, commands, expected outputs, dry mode."""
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
sys.path.insert(0, str(REPO / "scripts" / "rounds" / "f01-latency"))

import common
from simulations.approximate_hits.online_sim import make_parser


def load(rnd):
    spec = importlib.util.spec_from_file_location("jobs", REPO / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def f01(monkeypatch, tmp_path):
    mod = load("f01-latency")
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    for dataset in common.CELLS:
        for cell, b in mod.cells(dataset):
            f = tmp_path / common.tuning_file(cell, mod.decision(dataset, cell), mod.DEEP.variant(dataset))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"stage1": {"ef": 16}}))
    return mod


def parse(cmd):
    tokens = shlex.split(cmd)
    return make_parser().parse_args(tokens[[i for i, t in enumerate(tokens) if t.endswith("online_sim.py")][0] + 1:])


def test_cells_cover_the_plan_budgets():
    mod = load("f01-latency")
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
    for p in ("0.2", "0.4", "0.6", "0.8"):
        assert f"rc-diffusiondb_b0.01_phi{p}_ours" in names
    other = [s[0] for s in f01.post("laion", "rc-diffusiondb", 0.03, 8)]
    assert not any("phi" in n for n in other) and "rc-diffusiondb_replay_ours" not in other
    last = [s[0] for s in f01.post("laion", "rc-diffusiondb", 0.1, 8)]
    assert "rc-diffusiondb_replay_ours" in last


def test_ours_commands_parse_and_compose_the_right_latency(f01):
    steps = {s[0]: s for s in f01.post("medrag", "medrag-ip-100k", 0.001, 8)}
    a = parse(steps["medrag-ip-100k_b0.001_ours"][1])
    assert a.budget == 0.001 and a.timing_every == 1 and a.log_served and a.seed == 0 and a.R == 100 and a.max_ball_k == 50
    assert a.timing_compose.endswith("medrag-ip-100k_base/backend_s50_lat.npy") and a.core_shell_code == "pq"
    b = parse(steps["medrag-ip-100k_b0.001_phi0.4_ours"][1])
    assert abs(b.budget - 0.0004) < 1e-12 and b.timing_compose.endswith("medrag-ip-100k_b0.001_phi0.4_node/backend_s50_lat.npy")


def test_replay_commands(f01):
    steps = {s[0]: s for s in f01.post("spacev", "spacev-aker-0.6", 0.1, 8)}
    assert "--arm ours@0.01=" in steps["spacev-aker-0.6_replay_ours"][1] and "--arm ours@0.1=" in steps["spacev-aker-0.6_replay_ours"][1]
    node = steps["spacev-aker-0.6_b0.1_replay_node"][1]
    assert "--phi 0.0" in node and "--budget 0.1" in node and "--arm none" in node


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
    b = load("f01b-replay")
    with pytest.raises(SystemExit):
        b.post("medrag", "medrag-ip-100k", 0.003, 8)
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({f"medrag-ip-100k@{x:g}": {a: f"/x/{a}_{x:g}.json" for a in b.ARMS} for x in (0.001, 0.0003, 0.003)}))
    monkeypatch.setenv("RECAL_BASELINE_ARMS", str(manifest))
    (name, cmd, marker, keep), = b.post("medrag", "medrag-ip-100k", 0.003, 8)
    assert name == "medrag-ip-100k_replay_all" and "--arm qvcache@0.0003=/x/qvcache_0.0003.json" in cmd and "--arm none" in cmd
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
        (d / "backend_s50.json").write_text(json.dumps({"backend": {"mean_ms": ms}}))
        (d / "throughput.json").write_text(json.dumps({"runs": [{"threads": 1, "qps": 1.0}, {"threads": 16, "qps": qps}]}))

    def ours(name, ms, hit):
        d = tmp_path / name
        d.mkdir()
        (d / "ogreedy.json").write_text(json.dumps({"timing": {"lat_ms": [ms] * 4, "hit": [True] * int(4 * hit) + [False] * (4 - int(4 * hit))}}))

    def replay(name, arms):
        d = tmp_path / name
        d.mkdir()
        (d / "replay.json").write_text(json.dumps(arms))

    point("c_base", 10.0, 100.0)
    point("c_b0.01_node", 9.0, 105.0)
    ours("c_b0.01_ours", 5.0, 0.5)
    replay("c_replay_ours", [{"arm": "none", "qps": 100.0}, {"arm": "ours@0.01", "qps": 190.0,
                                                          "io": {"device_gb": 1.0, "backend_share": 0.8}}])
    replay("c_b0.01_replay_node", [{"arm": "none", "qps": 104.0}])
    point("c_b0.01_phi0.4_node", 9.5, 102.0)
    ours("c_b0.01_phi0.4_ours", 6.0, 0.4)
    replay("c_b0.01_phi0.4_replay", [{"arm": "none", "qps": 101.0}, {"arm": "ours_phi0.4", "qps": 150.0}])
    flags = summary.cell_tables(tmp_path)
    out = capsys.readouterr().out
    assert "0.01 | 1.111 | 1.050 | 2.000 | 1.900 | 0.500 | 1.040" in out
    assert "0.4 | 1.667 | 1.500" in out
    assert flags == ["backend_share < 0.9: c_replay_ours arm ours@0.01"]


def test_node_bytes_charges_vector_neighbors_and_map_entries(tmp_path):
    import struct
    from simulations.approximate_hits.node_bytes import max_degree_of, node_bytes
    assert node_bytes(100, 1, 64) == 104 + 260 + 40
    assert node_bytes(768, 4, 64) == 3072 + 260 + 40
    head = struct.pack("<ii", 9, 1) + struct.pack("<QQQQQ", 10, 100, 0, 100 + 4 * 65, 1)
    (tmp_path / "ann_disk.index").write_bytes(head.ljust(4096, b"\0"))
    assert max_degree_of(tmp_path, 100, 1) == 64


def test_stop_rule_step_and_check(f01, tmp_path):
    import numpy as np
    import summary
    steps = f01.post("medrag", "medrag-ip-100k", 0.003, 8)
    last = steps[-1]
    assert last[0] == "medrag-ip-100k_stop_rule" and "--stop-rule medrag-ip-100k 0.001 " in last[1]
    assert f"medrag-ip-100k_stop_rule/stop.json" in f01.expected("medrag", "medrag-ip-100k", 0.003)

    def point(name, ms):
        d = tmp_path / name
        d.mkdir()
        (d / "backend_s50.json").write_text(json.dumps({"backend": {"mean_ms": ms}}))

    point("c_base", 10.0)
    point("c_b0.01_node", 5.0)
    d = tmp_path / "c_b0.01_ours"
    d.mkdir()
    (d / "ogreedy.json").write_text(json.dumps({"timing": {"lat_ms": [8.0], "hit": [1.0]}}))
    res = summary.write_stop_rule(tmp_path, "c", 0.01, tmp_path / "s" / "stop.json")
    assert res["stop"] is True and json.loads((tmp_path / "s" / "stop.json").read_text())["node_lat_x"] == 2.0
    (d / "ogreedy.json").write_text(json.dumps({"timing": {"lat_ms": [2.0], "hit": [1.0]}}))
    assert summary.decision_check(tmp_path, "c", 0.01)["stop"] is False


def test_post_runs_the_base_point_once_per_cell(f01):
    for dataset in ("spacev", "triviaqa", "laion", "medrag"):
        for cell, budgets in f01.CELLS[dataset]:
            names = [s[0] for b in budgets for s in f01.post(dataset, cell, b, 4)]
            assert names.count(f"{cell}_base") == 1


def test_ours_step_is_pinned_to_the_recal_block(f01):
    dataset = "spacev"
    cell, b = f01.cells(dataset)[0]
    name, cmd, _, _ = f01.ours_step(dataset, "x", cell, b, "lat.json", 16)
    assert "taskset -c 0-3 " in cmd
    assert "--core-threads 4" in cmd


def test_f01b_manifest_is_derived_from_f07_outputs(f01, monkeypatch, tmp_path):
    b = load("f01b-replay")
    import baseline_settings as bs

    monkeypatch.setattr(common, "RES", str(tmp_path / "res"))
    dataset = "medrag"
    cell, _ = b.cells(dataset)[0]
    budget = b.F01.budgets(dataset, cell)[0]
    f07 = b._load("f07-aker")
    for mode in ("aker", "prox"):
        f = f07.out_dir(dataset, cell, budget, bs.T0, 10, mode) / "aker.json"
        f.parent.mkdir(parents=True)
        f.write_text("{}")
    d = bs.qv_cell_dir(cell, budget)
    (d / "runs").mkdir(parents=True)
    (d / "final.json").write_text(json.dumps({"setting": "s1"}))
    (d / "runs" / "timed_s1.json").write_text("{}")
    got = b.derive_table(dataset)[f"{cell}@{budget:g}"]
    assert set(got) == set(b.ARMS)
    assert got["qvcache"].endswith("timed_s1.json")
    (d / "runs" / "timed_s1.json").unlink()
    assert "qvcache" not in b.derive_table(dataset)[f"{cell}@{budget:g}"]
