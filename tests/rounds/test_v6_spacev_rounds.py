import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
CELL = "spacev-aker-0.6"
UNTIMED = ("p94-v6-headline", "p94c-v6-headline-v13", "p95-v6-tsweep", "p95b-v6-vark", "p95c-v6-ablations", "p95d-v6-oracle", "p95e-v6-sensitivity",
           "p96-v6-newbudgets")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 128 if cell == CELL else 100)


def test_arm_rounds_keep_only_the_changed_cell(repo):
    for rnd in UNTIMED:
        run = lib.load_jobs(rnd)
        assert {c for c, _ in run.cells("spacev")} <= {CELL}, rnd
        assert run.cells("laion") == [] or all(c == CELL for c, _ in run.cells("laion")), rnd


def test_headline_uses_rule_pair_and_new_labels(repo):
    run = lib.load_jobs("p94-v6-headline")
    cells = run.cells("spacev")
    assert cells[0] == (CELL, 0.01)
    jobs = run.jobs("spacev", CELL, 0.01, 8)
    assert [n for n, _ in jobs] == [f"{CELL}_b0.01_s{s}" for s in (0, 1, 2)]
    for name, sets in jobs:
        arm = lib.parse(common.run_command(sets))
        assert (arm.R, arm.max_ball_k) == (128, 100)
        assert arm.abstain_restart is True
        assert "backends/spacev-aker-0.6-r128/diskann.npz" in arm.backend_file
        assert str(common.RUNS / "p94-v6-headline") in arm.out


def test_oracle_stays_without_debt_budget(repo):
    run = lib.load_jobs("p95d-v6-oracle")
    [(name, sets)] = run.jobs("spacev", CELL, 0.01, 8)
    arm = lib.parse(common.run_command(sets))
    assert arm.debt_budget == 0 and arm.R == 128


def test_scaling_keeps_exact_backend_pair_with_restart(repo):
    run = lib.load_jobs("p99-v6-scaling")
    cells = run.cells("spacev")
    assert {c.split("-n")[1] for c, _ in cells} == {"30000000", "100000000"}
    assert all("0.6" in c and b == 0.01 for c, b in cells)
    cell, budget = cells[0]
    jobs = run.jobs("spacev", cell, budget, 8)
    assert len(jobs) == 3
    arm = lib.parse(common.run_command(jobs[0][1]))
    assert (arm.R, arm.max_ball_k) == (100, 50) and arm.abstain_restart is True
    assert arm.backend_file in (None, "")


def test_timed_latency_round_uses_v6_and_old_inputs(repo):
    run = lib.load_jobs("p99zzs1-v6-spacev-latency")
    assert run.cells("spacev")[0] == (CELL, 0.01)
    assert run.cells("laion") == []
    steps = run.post("spacev", CELL, 0.01, 8)
    names = [s[0] for s in steps]
    assert names[0] == f"{CELL}_b0.01_ours"
    assert f"{CELL}_b0.01_phi0.25_replay" in names and f"{CELL}_b0.01_phi0.75_replay" in names
    arm = lib.parse(steps[0][1])
    assert (arm.R, arm.max_ball_k, arm.abstain_restart) == (128, 100, True)
    assert str(run.old_root("spacev")) in arm.timing_compose
    assert str(common.RUNS / "p99zzs1-v6-spacev-latency") in arm.out
    replay = run.post("spacev", CELL, 0.003, 8)[-1]
    assert replay[0] == f"{CELL}_replay_ours" and "--k-deep 128" in replay[1] and "--node-budget 0.1" in replay[1] and "--node-budget 0.01" in replay[1]


def test_zipf099_timed_round_keeps_r100_and_old_inputs(repo):
    cell = "spacev-aker-0.99"
    run = lib.load_jobs("p99zzs9-v6-spacev099-latency")
    assert run.cells("spacev") == [(cell, 0.01), (cell, 0.1)]
    assert run.cells("laion") == []
    steps = run.post("spacev", cell, 0.01, 8)
    names = [s[0] for s in steps]
    assert names[0] == f"{cell}_b0.01_ours"
    assert f"{cell}_b0.01_phi0.25_replay" in names and f"{cell}_b0.01_phi0.75_replay" in names
    arm = lib.parse(steps[0][1])
    assert (arm.R, arm.max_ball_k, arm.abstain_restart) == (100, 50, True)
    assert str(run.old_root("spacev")) in arm.timing_compose
    assert str(common.RUNS / "p99zzs9-v6-spacev099-latency") in arm.out
    assert not any(s[0].endswith("_replay_ours") for s in steps)
    last = run.post("spacev", cell, 0.1, 8)
    assert [s[0] for s in last] == [f"{cell}_b0.1_ours", f"{cell}_replay_ours"]
    assert "--k-deep 100" in last[-1][1] and "--node-budget 0.1" in last[-1][1] and "--node-budget 0.01" in last[-1][1]


def test_drift_replay_reuses_old_baselines_and_runs_v6_recal(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    monkeypatch.setenv("RECAL_FINAL_RUNS", str(tmp_path / "final"))
    for mode in ("aker", "prox"):
        aker = tmp_path / "final" / "p16c-aker-timed" / "spacev" / f"{CELL}_b0.01_{mode}_timed_multishift" / "out" / "aker.json"
        aker.parent.mkdir(parents=True)
        aker.write_text("{}")
    lat = tmp_path / common.RES / "timing_v6" / CELL / "backend_s50_lat.npy"
    lat.parent.mkdir(parents=True)
    lat.write_text("")
    run = lib.load_jobs("p99zzs2-v6-spacev-drift-replay")
    assert run.cells("spacev")[0][0] == CELL
    steps = run.post("spacev", CELL, 0.01, 8)
    names = [s[0] for s in steps]
    assert not any("qvcache" in n for n in names)
    assert names[-1] == f"{CELL}_replay"
    ours = lib.parse(steps[0][1])
    assert (ours.R, ours.max_ball_k, ours.abstain_restart) == (128, 100, True)
    assert "p16f-drift-rerun" in steps[-1][1] and "qv.json" in steps[-1][1]
    assert "--k-deep 128" in steps[-1][1]
    assert not any(f.startswith(f"{CELL}_qvcache") for f in run.expected("spacev", CELL, 0.01))


def test_scaling_pairs_are_100m_seeds_0_1_restart_on_and_off(repo):
    run = lib.load_jobs("p99z-v6-scaling-repeats")
    cells = run.cells("spacev")
    assert len(cells) == 1 and cells[0][1] == 0.01 and cells[0][0].endswith("-n100000000")
    jobs = run.jobs("spacev", cells[0][0], 0.01, 8)
    names = [n for n, _ in jobs]
    assert names == [f"{cells[0][0]}_b0.01_s{s}_{m}" for s in (0, 1) for m in ("on", "off")]
    for name, sets in jobs:
        arm = lib.parse(common.run_command(sets))
        assert arm.abstain_restart is name.endswith("_on") and (arm.R, arm.max_ball_k) == (100, 50)
        assert f"/p99z-v6-scaling-repeats/spacev/{name}" in arm.out


@pytest.mark.parametrize("rnd", ["p94-v6-headline", "p94c-v6-headline-v13", "p96-v6-newbudgets"])
def test_headline_has_three_seeds_at_every_budget(repo, rnd):
    run = lib.load_jobs(rnd)
    for cell, budget in run.cells("spacev"):
        names = [n for n, _ in run.jobs("spacev", cell, budget, 8)]
        assert names == [f"{cell}_b{budget:g}_s{s}" for s in (0, 1, 2)], (cell, budget)
        files = run.expected("spacev", cell, budget)
        assert all(any(f.startswith(n + "/") for f in files) for n in names)


@pytest.mark.parametrize("rnd,modes", [("p94a-v6-clearing-030m099", ("off", "on")), ("p94b-v6-clearing-control", ("off2",))])
def test_clearing_runs_differ_only_in_the_restart_flag(repo, rnd, modes):
    run = lib.load_jobs(rnd)
    cells = run.cells("spacev")
    assert len(cells) == 1 and cells[0] == ("spacev-aker-0.99-n30000000", 0.01)
    jobs = run.jobs("spacev", cells[0][0], 0.01, 8)
    assert [n for n, _ in jobs] == [f"{cells[0][0]}_b0.01_s0_{m}" for m in modes]
    for name, sets in jobs:
        arm = lib.parse(common.run_command(sets))
        assert arm.abstain_restart is name.endswith("_on") and (arm.R, arm.max_ball_k) == (100, 50)
        assert f"/{rnd}/spacev/{name}" in arm.out and arm.seed == 0
    files = run.expected("spacev", *cells[0])
    assert [f.rsplit("/", 2)[-2] for f in files] == [n for n, _ in jobs]


def test_seeds12_diagnostic_is_restart_off(repo):
    run = lib.load_jobs("p95d2-v6-seeds12-030m099")
    cell, budget = run.cells("spacev")[0]
    assert cell == "spacev-aker-0.99-n30000000" and budget == 0.01
    jobs = run.jobs("spacev", cell, budget, 8)
    assert [n for n, _ in jobs] == [f"{cell}_b0.01_s{s}" for s in (1, 2)]
    for name, sets in jobs:
        arm = lib.parse(common.run_command(sets))
        assert arm.abstain_restart is False and arm.seed == int(name[-1]) and (arm.R, arm.max_ball_k) == (100, 50)
        assert f"/p95d2-v6-seeds12-030m099/spacev/{name}" in arm.out


def test_rebuild_time_round_runs_one_measurement(repo):
    run = lib.load_jobs("p99zzs1c-rebuild-time")
    cell, budget = run.cells("spacev")[0]
    steps = run.post("spacev", cell, budget, 8)
    assert [s[0] for s in steps] == ["rebuild_time"]
    assert "rebuild_time.py" in steps[0][1] and "560186" in steps[0][1]
    assert run.expected("spacev", cell, budget) == ["rebuild_time/rebuild_time.json"]


def test_scaling099_rounds_cover_every_cell_once_with_three_seeds(repo):
    seen = []
    for rnd in ("p99zzs1d-v6-scaling099", "p99zzs1e-v6-scaling099-100m10"):
        run = lib.load_jobs(rnd)
        for cell, budget in run.cells("spacev"):
            names = [n for n, _ in run.jobs("spacev", cell, budget, 8)]
            assert names == [f"{cell}_b{budget:g}_s{s}" for s in (0, 1, 2)], (cell, budget)
            for name, sets in run.jobs("spacev", cell, budget, 8):
                arm = lib.parse(common.run_command(sets))
                assert arm.abstain_restart is True and arm.core_seq_build is True and (arm.R, arm.max_ball_k) == (100, 50)
                assert f"/{rnd}/spacev/{name}" in arm.out and "0.99" in cell
            seen.append((cell, budget))
    assert len(seen) == len(set(seen)) == 9 and ("spacev-aker-0.99-n30000000", 0.01) not in seen
    assert ("spacev-aker-0.99-n100000000", 0.1) in seen


V13_ROUNDS = {
    "p99zzs3-v13-updates": ("spacev", 12),
    "p99zzs4-v13-vark": ("spacev", 3),
    "p99zzs5-v13-scaling06-small": ("spacev", 18),
    "p99zzs6-v13-scaling06-100m10-30m10": ("spacev", 6),
}


@pytest.fixture
def inputs(repo, tmp_path, monkeypatch):
    """Settings and prepared folders that earlier rounds leave on the instance."""
    import baselines
    monkeypatch.setattr(baselines, "tuned", lambda cell, budget: {"aker": {}, "prox": {}})
    for fam in ("spacev", "triviaqa"):
        pq = tmp_path / common.RES / "backends" / f"{fam}-lancepq"
        pq.mkdir(parents=True, exist_ok=True)
        (pq / "ann_pq_compressed.bin").write_text("")


@pytest.mark.parametrize("rnd", sorted(V13_ROUNDS))
def test_v13_rounds_run_final_v6_with_sequential_build(inputs, rnd):
    dataset, n_runs = V13_ROUNDS[rnd]
    run = lib.load_jobs(rnd)
    count = 0
    for cell, budget in run.cells(dataset):
        for name, sets in run.jobs(dataset, cell, budget, 8):
            arm = lib.parse(common.run_command(sets))
            assert arm.abstain_restart is True and arm.core_seq_build is True, name
            assert f"/{rnd}/{dataset}/{name}" in arm.out
            count += 1
    assert count == n_runs


@pytest.mark.parametrize("rnd,dataset", [("p99zzs7-v13-lance-spacev", "spacev"), ("p99zzs8-v13-tq-lance-spacev", "triviaqa")])
def test_v13_lance_rounds_use_final_v6(inputs, rnd, dataset):
    run = lib.load_jobs(rnd)
    cells = run.cells(dataset)
    assert cells
    seen = 0
    for cell, budget in cells:
        for name, sets in run.jobs(dataset, cell, budget, 8):
            arm = lib.parse(common.run_command(sets))
            assert arm.abstain_restart is True and arm.core_seq_build is True
            assert (arm.R, arm.max_ball_k) == (100, 50) and f"/{rnd}/" in arm.out
            seen += 1
    assert seen > 0


V13_099 = {
    "p99zzsa-v13-headline099": 6,
    "p99zzsb-v13-newbudgets099": 6,
    "p99zzsc-v13-tsweep099": 3,
    "p99zzsd-v13-ablations099": 14,
    "p99zzse-v13-oracle099": 1,
    "p99zzsf-v13-sensitivity099": 10,
}


@pytest.mark.parametrize("rnd", sorted(V13_099))
def test_zipf099_untimed_rounds_keep_r100_and_run_v13(inputs, rnd):
    run = lib.load_jobs(rnd)
    count = 0
    for cell, budget in run.cells("spacev"):
        assert cell == "spacev-aker-0.99"
        for name, sets in run.jobs("spacev", cell, budget, 8):
            arm = lib.parse(common.run_command(sets))
            assert arm.abstain_restart is True and arm.core_seq_build is True, name
            assert arm.R == 100, name
            assert f"/{rnd}/spacev/{name}" in arm.out
            count += 1
    assert count == V13_099[rnd]


def test_zipf099_latency_newbudgets_round(repo):
    cell = "spacev-aker-0.99"
    run = lib.load_jobs("p99zzsg-v13-latency099-newbudgets")
    assert run.cells("spacev") == [(cell, 0.003), (cell, 0.03)]
    steps = run.post("spacev", cell, 0.003, 8)
    assert [s[0] for s in steps] == [f"{cell}_b0.003_ours"]
    arm = lib.parse(steps[0][1])
    assert (arm.R, arm.max_ball_k, arm.abstain_restart, arm.budget) == (100, 50, True, 0.003)
    assert str(common.RUNS / "p99zzsg-v13-latency099-newbudgets") in arm.out
    assert "p01e-latency" in arm.timing_compose
