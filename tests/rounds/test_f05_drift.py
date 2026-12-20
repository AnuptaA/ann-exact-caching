import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

from roundlib import REPO, fake_repo, load_jobs, parse  # isort: skip

import baselines
import common

run = load_jobs("f05-drift")
LAT = {d: run.lat_file(c, st) for d, (c, _, st) in run.DRIFT.items()}


def setup(dataset, monkeypatch, tmp_path, aker=True):
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    fake_repo(tmp_path, monkeypatch, latency=[LAT[dataset]])
    cell, budget = run.cells(dataset)[0]
    stream = run.stream_of(cell)
    for mode in ("aker", "prox") if aker else ():
        f = run.phase7_aker(dataset, cell, budget, mode, stream)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("{}")
    return cell, budget


@pytest.mark.parametrize("dataset,stream,oracle", [("spacev", "multishift", False), ("triviaqa", "shift", True),
                                                   ("laion", "shift", True), ("medrag", "shift", True)])
def test_untimed_jobs_and_oracle(dataset, stream, oracle, monkeypatch, tmp_path):
    cell, budget = setup(dataset, monkeypatch, tmp_path)
    args = {n: parse(common.run_command(s)) for n, s in run.jobs(dataset, cell, budget, 8)}
    assert len(args) == (5 if oracle else 3)
    none, debt, hold = (args[f"{cell}_drift_{v}_s1"] for v in ("none", "debt", "hold"))
    assert none.stream == debt.stream == hold.stream == stream and none.seed == 1 and none.timing_compose is None
    assert none.debt_budget == 0 and not none.debt_auto and debt.debt_budget == 60 and debt.debt_auto
    assert hold.detect == ["score"] and hold.alarm_mode == "hold" and hold.drift_queries == 1000 and hold.debt_budget == 0
    assert (f"{cell}_oracleA_s0" in args) == oracle
    if oracle:
        assert args[f"{cell}_oracleB_s0"].stream == "shiftB" and args[f"{cell}_oracleA_s0"].warmup == 20000
        assert args[f"{cell}_oracleA_s0"].debt_budget == 60 and args[f"{cell}_oracleA_s0"].backend_file


def test_timed_part_and_replay(monkeypatch, tmp_path):
    cell, budget = setup("triviaqa", monkeypatch, tmp_path)
    steps = run.post("triviaqa", cell, budget, 8)
    names = [s[0] for s in steps]
    assert names == [f"{cell}_drift_{v}_timed_s0" for v in ("none", "debt", "hold")] + [f"{cell}_qvcache_timed", f"{cell}_replay"]
    by = {s[0]: s for s in steps}
    for v in ("none", "debt", "hold"):
        a = parse(by[f"{cell}_drift_{v}_timed_s0"][1])
        assert a.timing_every == 1 and a.timing_compose.endswith("backend_s50_lat.npy") and a.seed == 0 and a.stream == "shift"
        assert by[f"{cell}_drift_{v}_timed_s0"][2].endswith("ogreedy.json")
    qv = by[f"{cell}_qvcache_timed"]
    assert "baseline_runs.py qv-drift" in qv[1] and "--stream shift" in qv[1] and "--qv-res qvcache_det" in qv[1]
    assert qv[2].endswith("runs/qv.json") and "QV_DIR=" in qv[1]
    replay = by[f"{cell}_replay"][1]
    assert replay.count("--arm ") == 7 and "--arm none" in replay and "--per-batch 1000" in replay and "--stream-name shift" in replay
    assert f"--arm aker={tmp_path}/runs/f07-aker/triviaqa/{cell}_b0.01_aker_timed_shift/out/aker.json" in replay
    assert "--k-deep 100" in replay and f"--workload {cell}" in replay and "--n 1000000" in replay


def test_replay_needs_the_phase7_aker_runs(monkeypatch, tmp_path):
    cell, budget = setup("triviaqa", monkeypatch, tmp_path, aker=False)
    with pytest.raises(SystemExit):
        run.post("triviaqa", cell, budget, 8)


def test_shifted_latency_file_is_preferred(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch, latency=[run.lat_file("medrag-ip-100k", "shift")])
    shifted = tmp_path / f"{common.RES}/timing_v6/medrag-ip-100k/backend_s50_shift_lat.npy"
    shifted.write_bytes(b"")
    assert run.lat_file("medrag-ip-100k", "shift").endswith("backend_s50_shift_lat.npy")


def test_dry_run_is_short(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", True)
    cell, budget = setup("laion", monkeypatch, tmp_path)
    assert {parse(common.run_command(s)).max_queries for _, s in run.jobs("laion", cell, budget, 8)} == {60000}
    by = {s[0]: s for s in run.post("laion", cell, budget, 8)}
    assert "--n 3000" in by[f"{cell}_replay"][1] and "--max-queries 60000" in by[f"{cell}_qvcache_timed"][1]
    assert parse(by[f"{cell}_drift_debt_timed_s0"][1]).max_queries == 60000


def test_expected_matches_jobs_and_steps(monkeypatch, tmp_path):
    cell, budget = setup("medrag", monkeypatch, tmp_path)
    files = set(run.expected("medrag", cell, budget))
    for name, _ in run.jobs("medrag", cell, budget, 8):
        assert f"{name}/ogreedy.json" in files
    for name, _, marker, _ in run.post("medrag", cell, budget, 8):
        assert f"{name}/DONE" in files and marker.split(f"{name}/", 1)[1] in {f.split(f"{name}/", 1)[1] for f in files if f.startswith(name)}


def test_missing_inputs_stop_early(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch, latency=[])
    cell, budget = run.cells("spacev")[0]
    with pytest.raises(SystemExit):
        run.jobs("spacev", cell, budget, 8)
    fake_repo(tmp_path / "b", monkeypatch, tuned=False, latency=[LAT["spacev"]])
    with pytest.raises(SystemExit):
        run.jobs("spacev", cell, budget, 8)


def test_replay_and_qv_options_exist():
    text = (REPO / "simulations/approximate_hits/throughput_replay.py").read_text()
    for flag in ("--workload", "--arm", "--clients", "--backend-procs", "--n", "--io-complete", "--k-deep", "--stream-name", "--per-batch", "--out"):
        assert f'"{flag}"' in text
    qv = (REPO / "simulations/approximate_hits/qv_real.py").read_text()
    for flag in ("--cell", "--out", "--D", "--mini", "--p", "--pca-dim", "--buckets", "--memory-L", "--strategy", "--det", "--timed",
                 "--max-queries"):
        assert f'"{flag}"' in qv


def test_round_files_and_baselines_helper():
    for d in ("spacev", "triviaqa", "laion", "medrag"):
        assert (REPO / "scripts/rounds/f05-drift" / f"{d}.sh").exists()
    assert (REPO / "scripts/rounds/f05-drift/BRANCH").read_text().strip() == "recal"
    assert baselines.replay_command("c", "shift", ["none"], 100, "o.json").startswith("PYTHONPATH=. ")


def test_dry_run_keeps_every_arm_kind(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", True)
    cell, budget = setup("triviaqa", monkeypatch, tmp_path)
    _, jobs = common.dry_trim([(cell, budget)], lambda c, b: run.jobs("triviaqa", c, b, 8))
    assert len(jobs) == 5
    steps = run.post("triviaqa", cell, budget, 8)
    assert len({common.job_kind(cell, s[0]) for s in steps}) == 5
