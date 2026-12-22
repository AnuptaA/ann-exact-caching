"""Phase 7 and 8 baseline rounds: step lists, dry trimming, selection from tuning runs, tuned-settings files, scale cells."""
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent.parent
os.environ["RECAL_REPO"] = str(REPO)

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")
sys.path.insert(0, str(REPO / "scripts" / "rounds"))

import baseline_settings as bs
import common

ROUNDS = ("p03-aker", "p04-qvcache", "p16-scale-prep", "p17a-scale-ours", "p18b-scale-aker")


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), REPO / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def dry(monkeypatch):
    monkeypatch.setattr(common, "DRY", True)


@pytest.mark.parametrize("rnd", ROUNDS)
def test_round_files(rnd):
    d = REPO / "scripts" / "rounds" / rnd
    assert (d / "BRANCH").read_text().strip() == "recal"
    names = ["spacev"] if "scale" in rnd else ["spacev", "triviaqa", "laion", "medrag"]
    for n in names:
        assert f"run.py {rnd} {n}" in (d / f"{n}.sh").read_text()


@pytest.mark.parametrize("rnd", ("p03-aker", "p04-qvcache"))
@pytest.mark.parametrize("dataset", ("spacev", "triviaqa", "laion", "medrag"))
def test_phase7_cells_and_steps(rnd, dataset):
    mod = load(rnd)
    cells = mod.cells(dataset)
    assert cells and all(b < 1.0 for _, b in cells)
    for cell, budget in cells:
        names = [s[0] for s in mod.post(dataset, cell, budget, 8)]
        assert len(names) == len(set(names))
        assert mod.expected(dataset, cell, budget)
    decision = cells[0]
    assert decision in bs.DECISION
    assert any("_T0.8" in n for n in (s[0] for s in mod.post(dataset, *decision, 8)))


def test_phase7_dry_run_covers_every_arm(dry):
    steps = [s[0] for s in load("p03-aker").post("spacev", "spacev-aker-0.6", 0.01, 8)]
    for kind in ("tune", "select", "aker_timed", "prox_timed", "tune_T0.8", "tune_k5", "aker_timed_multishift"):
        assert any(n.endswith(kind) for n in steps), kind
    cmd = load("p03-aker").post("spacev", "spacev-aker-0.6", 0.01, 8)[1][1]
    assert "AKER_MAX_REQUESTS=30000" in cmd and "--rounds 2" in cmd and "_dry" in cmd
    qv = [s[0] for s in load("p04-qvcache").post("medrag", "medrag-ip-100k", 0.001, 8)]
    for kind in ("build_qvcache", "cell", "tune", "refine", "final", "tuned", "timed", "refine_T0.8", "final_T0.8", "k5_final", "untuned"):
        assert any(n.endswith(kind) for n in qv), kind
    assert not any("_timed_" in n for n in qv)
    assert not any("untuned" in s[0] for s in load("p04-qvcache").post("triviaqa", "triviaqa-ip-0.6", 0.01, 8))


def test_qvcache_t_sweep_refines_at_the_floor_before_its_final(dry):
    steps = {s[0]: s for s in load("p04-qvcache").post("medrag", "medrag-ip-100k", 0.001, 8)}
    names = list(steps)
    refine = next(n for n in names if n.endswith("refine_T0.8"))
    final = next(n for n in names if n.endswith("final_T0.8"))
    assert names.index(refine) < names.index(final)
    assert f"--target {0.8 - bs.QV_TOL:g}" in steps[refine][1]
    assert f"--target 0.8 --tol {bs.QV_TOL:g}" in steps[final][1]


def test_dry_results_do_not_mix_with_real_ones(monkeypatch):
    real = (bs.aker_tune_dir(), bs.tuned_path("aker", "c", 0.01), bs.qv_res())
    monkeypatch.setattr(common, "DRY", True)
    dry = (bs.aker_tune_dir(), bs.tuned_path("aker", "c", 0.01), bs.qv_res())
    assert all(a != b for a, b in zip(real, dry))


def test_selection_floor_and_label_constants(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "RES", str(tmp_path))
    d = bs.aker_tune_dir() / "cellx" / "trace_b0.01"
    d.mkdir(parents=True)
    (d / "POOL_FRAC").write_text("0.006\n")
    for name, hit, ret in [("prox_0.05", 0.30, 0.895), ("prox_0.1", 0.35, 0.85), ("init_at0.25_0.01", 0.20, 0.91), ("init_at0.1_0.02", 0.25, 0.80),
                           ("init_at0.25_al1.25_fs16_fc8_0.01", 0.22, 0.90)]:
        (d / f"{name}.json").write_text(json.dumps({"summary": {"hit_rate": hit, "retention_vs_backend": ret}}))
    out = bs.select_aker("cellx", 0.01, 0.9, 10)
    assert out["prox"]["x"] == 0.05 and out["prox"]["meets"] and out["aker"]["series"] == "init_at0.25_al1.25_fs16_fc8"
    assert out["pool_frac"] == 0.006 and out["labels"] == "diskann" and out["tol"] == 0.01
    monkeypatch.setattr(bs, "AKER_TOL", 0.0)
    out = bs.select_aker("cellx", 0.01, 0.9, 10)
    assert out["prox"]["x"] == 0.1 or not out["prox"]["meets"]
    agg = json.loads((tmp_path / "baselines" / "tuned_settings.json").read_text())
    assert set(agg["cellx|0.01"]) == {"aker", "prox"} and "frac" in agg["cellx|0.01"]["prox"]


def test_tuned_qv_writes_the_setting(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "RES", str(tmp_path))
    d = bs.qv_cell_dir("cellx", 0.01)
    (d / "runs").mkdir(parents=True)
    (d / "final.json").write_text(json.dumps(dict(setting="s1", hit_mean=0.4, retention_mean=0.91, meets_target_fresh=True)))
    args = dict(D=0.05, mini=2, p=0.5, pca_dim=16, buckets=8, memory_L=128, strategy="SEQUENTIAL_LRU_ADAPTIVE",
                max_regions=5000, capacity=900, regions_charged=4000)
    (d / "runs" / "full_s1.json").write_text(json.dumps(dict(args=args)))
    bs.tuned_qv("cellx", 0.01, 0.9, 10)
    got = json.loads(bs.tuned_path("qvcache", "cellx", 0.01).read_text())
    assert got["args"]["D"] == 0.05 and got["meets"]
    assert got["args"]["max_regions"] == 5000 and got["args"]["capacity"] == 900
    assert json.loads((tmp_path / "baselines" / "tuned_settings.json").read_text())["cellx|0.01"]["qvcache"]["mini"] == 2


def test_grids_are_constants_in_the_commands():
    cmd = bs.aker_tune_cmd("spacev-aker-0.6", 0.01)
    assert "--prox-grid 0.005 0.01" in cmd and "--alpha-t 0.25 0.1 0.5" in cmd and "--rounds 3" in cmd
    assert "--rounds 4" in bs.aker_tune_cmd("spacev-aker-0.6", 0.01, 0.8)
    assert "--target 0.89" in cmd and "AKER_PREFIX_REQ=40000" in cmd and "pool-frac" in cmd and "--backend-file" in cmd
    assert len(bs.qv_grid()) == 58 and bs.QV_TOL == bs.AKER_TOL == 0.01 and bs.LABELS == "diskann"


def test_scaling_prefixes_use_exact_labels_and_the_others_diskann():
    scale = "spacev-aker-0.6-n30000000"
    assert bs.labels_of(scale) == "exact" and bs.labels_of("spacev-aker-0.6") == "diskann"
    assert "--backend-file" not in bs.aker_tune_cmd(scale, 0.01)
    assert bs.aker_stamp(scale, 0.01)["labels"] == "exact" and bs.qv_stamp(scale, 0.01)["labels"] == "exact"
    assert bs.aker_stamp("spacev-aker-0.6", 0.01)["labels"] == "diskann"


def test_qv_grid_caps():
    g = bs.qv_grid()
    assert len(set(g)) == len(g) and all(len(x) == 6 for x in g)
    assert sorted({x[5] for x in g}) == [0, 1000, 5000, 20000]
    assert all(x[1:3] == (2, 0.9) for x in g if x[5])
    assert bs.baseline_stamp.digest(g) != bs.baseline_stamp.digest([x for x in g if not x[5]])


def test_scale_rounds(dry):
    assert bs.scale_cells()[0] == ("spacev-aker-0.6-n1000000", 0.01) and len(bs.scale_cells()) == 20
    assert bs.scale_split("spacev-aker-0.99-n30000000") == ("0.99", 30000000)
    prep = load("p16-scale-prep")
    assert [s[0] for s in prep.post("spacev", "spacev-aker-0.6-n30000000", 0.01, 8)] == [
        "fetch_spacev1b", "base_100m", "spacev-aker-0.6_check", "spacev-aker-0.6-n30000000_prep"]
    ours = load("p17a-scale-ours")
    (name, sets), = [j for j in ours.jobs("spacev", "spacev-aker-0.6-n1000000", 0.01, 8) if j[0].endswith("_s0")]
    cmd = common.run_command(sets)
    assert "--core-shell-code sq" in cmd and "--backend-file" not in cmd and "--max-queries 30000" in cmd
    assert "online/spacev-aker-0.6-n1000000" in cmd
    for rnd in ("p18b-scale-aker",):
        steps = load(rnd).post("spacev", "spacev-aker-0.6-n1000000", 0.01, 8)
        assert any(s[0].endswith("select") or s[0].endswith("tuned") for s in steps)
    assert [mod.cells("scale") for mod in (prep, ours)] == [[], []]
    assert len(prep.cells("spacev")) == 20
    assert all(not (REPO / "scripts/rounds" / r / "scale.sh").exists() and (REPO / "scripts/rounds" / r / "spacev.sh").exists()
               for r in ("p16-scale-prep", "p17a-scale-ours", "p18b-scale-aker"))
    assert all("f07" < r for r in ("p16-scale-prep", "p17a-scale-ours", "p18b-scale-aker"))


def test_dry_trim_picks_the_smallest_scale_prefix(dry):
    mod = load("p17a-scale-ours")
    cells, js = common.dry_trim(mod.cells("spacev"), lambda c, b: mod.jobs("spacev", c, b, 8))
    assert cells == [("spacev-aker-0.6-n1000000", 0.01)] and len(js) == 1


def test_timed_aker_command_parses(monkeypatch, tmp_path):
    import shlex
    from simulations.approximate_hits.online_sim import make_parser

    monkeypatch.setattr(common, "DRY", False)
    for mode, extra in (("aker", dict(series="init_at0.25", x=0.02)), ("prox", dict(series="prox", x=0.05))):
        path = bs.tuned_path("aker", "spacev-aker-0.99", 0.01, 0.9, 100)
        monkeypatch.setattr(common, "REPO", tmp_path)
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(json.dumps({"aker": dict(series="init_at0.25", x=0.02), "prox": dict(series="prox", x=0.05),
                                                 "stamp": bs.baseline_stamp.digest(bs.aker_stamp("spacev-aker-0.99", 0.01, 100))}))
        seen = {}
        monkeypatch.setattr(bs.subprocess, "run", lambda cmd, **kw: seen.setdefault("cmd", cmd) and type("R", (), {"returncode": 0})())
        assert bs.timed_aker(mode, "spacev-aker-0.99", 0.01, 0.9, 100, str(tmp_path / "o")) == 0
        cmd = seen["cmd"]
        assert ("AKER_INIT_FRAC=0.02" in cmd and "libakershim_init.so" in cmd) == (mode == "aker")
        assert ("aker_prox/build/lib" in cmd) == (mode == "prox")
        tokens = shlex.split(cmd.split("online_sim.py ", 1)[1])
        args = make_parser().parse_args(tokens)
        assert args.method == "aker" and args.aker_real and args.k == 100 and args.timing_compose.endswith("-k100/backend_s50_lat.npy")
        assert args.backend_file.endswith("spacev-aker-0.99-k100/diskann.npz") and args.aker_real_delta == 0
        assert (args.aker_real_prox == 0.05) == (mode == "prox")
        assert args.timing_every == 1 and args.timing_compose_every == 50


def test_byte_models_size_baselines_from_the_same_budget():
    n, d = 10_000_000, 100
    m = 0.01 * n * d * 1                        # SPACEV: int8, 100 bytes per vector
    ratios = dict(entries_per_object=0.2, aliases_per_object=0.1)
    slots = bs.aker_pool_slots(0.01, n, d, 1, 10, ratios)
    per = bs.aker_object_bytes(d, 1) + 0.2 * bs.aker_entry_bytes(d, 1, 10) + 0.1 * bs.aker_alias_bytes(d, 1)
    assert slots == int(m / per) and slots < 0.01 * n
    points = bs.qv_points(0.01, n, d, 1)
    assert points % 4 == 0 and points * bs.qv_point_bytes(d, 1) + bs.qv_fixed_bytes(d, 32) <= m and points < slots
    n, d = 1_000_000, 512                       # float32 cells
    assert bs.aker_pool_slots(0.01, n, d, 4, 10, ratios) < 0.01 * n


def test_byte_models_count_the_audited_structures():
    d = 100
    # vectors at native precision (int8 here), other structures at logical bytes
    assert bs.aker_object_bytes(d, 1) == 56 + 32 + d
    assert bs.aker_object_bytes(768, 4) == 56 + 32 + 4 * 768
    assert abs(bs.faiss_hnsw_bytes(4) - (12 + 4 * (8 + 4 / 3))) < 1e-9
    assert bs.aker_entry_bytes(d, 1, 10) == 80 + 80 + 32 + 56 + d + (d + bs.faiss_hnsw_bytes(4) + 8 + 32)
    # QVCache: vector at native precision, graph row at degree aligned_dim (104, 4-byte links), row header and tag maps
    assert bs.qv_point_bytes(100, 1) == 100 + 4 * 104 + 24 + 12
    assert bs.qv_point_bytes(768, 4) == 4 * 768 + 4 * 768 + 36
    assert bs.qv_fixed_bytes(100, 32) == (32 * 100 + 100 + 64) * 4 + bs.QV_REGIONS_ALLOWANCE * (bs.QV_REGION_BASE_BYTES + 64)
    assert bs.qv_points(0.01, 10**7, 100, 1, regions=0) > bs.qv_points(0.01, 10**7, 100, 1)


def test_aker_series_names_round_trip():
    from simulations.approximate_hits.aker_real import aker_series as a
    assert a.make("init_at0.25") == "init_at0.25" and a.make("prox", fs=8, fc=16) == "prox"
    name = a.make("init_at0.9", al=1.25, fs=16, fc=8)
    assert name == "init_at0.9_al1.25_fs16_fc8"
    assert a.parse(name) == dict(mode="aker", at=0.9, al=1.25, fs=16, fc=8)
    assert a.split(f"{name}_0.05") == (name, 0.05) and a.split("prox_0.1") == ("prox", 0.1)
    assert a.env(name) == {"AKER_FILTER_EF_SEARCH": "16", "AKER_FILTER_EF_CONSTRUCTION": "8"} and a.env("prox") == {}


def test_timed_aker_uses_variant_and_pool(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "REPO", tmp_path)
    path = bs.tuned_path("aker", "spacev-aker-0.99", 0.01, 0.9, 10)
    (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / path).write_text(json.dumps({"stamp": bs.baseline_stamp.digest(bs.aker_stamp("spacev-aker-0.99", 0.01, 10)),
                                             "pool_frac": 0.006, "aker": dict(series="init_at0.9_al1.25_fs16_fc8", x=0.02),
                                             "prox": dict(series="prox", x=0.05)}))
    seen = {}
    monkeypatch.setattr(bs.subprocess, "run", lambda cmd, **kw: seen.setdefault("cmd", cmd) and type("R", (), {"returncode": 0})())
    assert bs.timed_aker("aker", "spacev-aker-0.99", 0.01, 0.9, 10, str(tmp_path / "o")) == 0
    cmd = seen["cmd"]
    assert "--aker-real-at 0.9 --aker-real-al 1.25 --aker-real-pool-frac 0.006" in cmd
    assert "AKER_FILTER_EF_SEARCH=16" in cmd and "AKER_FILTER_EF_CONSTRUCTION=8" in cmd


def test_eval_aker_command_carries_pool_and_variant():
    sys.path.insert(0, str(ROUNDS))
    import baselines
    cmd = baselines.eval_aker_command("aker", dict(series="init_at0.5_al1_fs32_fc16", frac=0.02, pool_frac=0.006), "p", 0.01, 10, "o")
    assert "--alpha-tighten 0.5" in cmd and "--alpha-loosen 1" in cmd and "--pool-frac 0.006" in cmd and "AKER_FILTER_EF_SEARCH=32" in cmd


def test_pca_check_is_a_decision_cell_step():
    mod = load("p04-qvcache")
    steps = [s[0] for s in mod.post("spacev", "spacev-aker-0.6", 0.01, 8)]
    assert any(n.endswith("_pcacheck") for n in steps)
    assert any(e.endswith("pca_check.json") for e in mod.expected("spacev", "spacev-aker-0.6", 0.01))


def test_aker_tune_stages(monkeypatch, tmp_path):
    sys.path.insert(0, str(REPO / "simulations" / "approximate_hits" / "aker_real"))
    import aker_tune as at

    monkeypatch.setattr(at, "OUT", tmp_path)
    monkeypatch.setattr(at, "PREFIX_REQ", 100)
    monkeypatch.setattr(at, "TARGET", 0.89)
    monkeypatch.setattr(at, "ROUNDS", 1)
    monkeypatch.setattr(at, "PROX_GRID", [0.05, 0.1])
    monkeypatch.setattr(at, "INIT_GRID", [0.01, 0.02])
    monkeypatch.setattr(at, "ALPHA_T", [0.25])
    ran = []

    def fake(prep, b, series, x, core):
        ran.append((bool(at.DIRSUF), series, x))
        f = at.cell_dir(prep, b) / f"{at.tag(series, x)}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"summary": {"hit_rate": 0.2 + x, "retention_vs_backend": 0.95 - x}}))

    monkeypatch.setattr(at, "run_one", fake)
    at.tune(["cellx:0.01"], 2, 0)
    pre = [r for r in ran if r[0]]
    full = [r for r in ran if not r[0]]
    assert len([r for r in pre if r[1] == "prox"]) == 2 and len(pre) == 4 + 13
    assert any("_al1.25" in r[1] for r in pre) and any("_fs64_fc32" in r[1] for r in pre)
    assert len(full) == 6 and all(f[1] in {r[1] for r in pre} for f in full)


def test_old_budgets_reproduce_the_pre_audit_sizes():
    n, d = 10_000_000, 100
    assert abs(bs.aker_pool_slots_old(0.01, n, d, 1, 10) / n - 0.00591) < 2e-5
    assert abs(bs.qv_points_old(0.01, n, d, 1) / n - 0.00277) < 2e-5
    assert bs.aker_pool_slots_old(0.01, n, d, 1, 10) > bs.aker_pool_slots(0.01, n, d, 1, 10, dict(entries_per_object=0.2, aliases_per_object=0.0))


def test_only_the_vector_only_robustness_rule_remains_and_it_is_untimed():
    for rnd in ("p03-aker", "p04-qvcache"):
        mod = load(rnd)
        for cell, budget in [("spacev-aker-0.6", 0.01), ("spacev-aker-0.99", 0.01), ("rc-diffusiondb", 0.01), ("triviaqa-ip-0.6", 0.01)]:
            names = [s[0] for s in mod.post("x", cell, budget, 1)]
            assert not any("oldbudget" in n or "oldcell" in n for n in names)
            assert any("vectoronly" in n or "vecbudget" in n for n in names) == ((cell, budget) in bs.DECISION)
            assert not any(common.is_timed_step(n) for n in names if "vectoronly" in n or "vecbudget" in n)


def test_sweeps_are_untimed_and_the_latency_point_stays_timed():
    mod = load("p03-aker")
    names = [s[0] for s in mod.post("x", "spacev-aker-0.99", 0.01, 1)]
    timed = [n for n in names if common.is_timed_step(n)]
    assert "spacev-aker-0.99_b0.01_aker_timed" in timed and "spacev-aker-0.99_b0.01_prox_timed" in timed
    assert not any(("_T0." in n or "_k" in n) for n in timed)
    assert any(n.endswith("aker_untimed_T0.8") for n in names) and any(n.endswith("prox_untimed_k5") for n in names)
    cmd = next(s[1] for s in mod.post("x", "spacev-aker-0.99", 0.01, 1) if s[0].endswith("aker_untimed_T0.8"))
    assert "untimed-aker" in cmd


def test_k100_tuning_reads_deep_labels(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    cell = "spacev-aker-0.99"
    assert bs.backend_file(cell).endswith(f"backends/{cell}/diskann.npz")
    assert bs.backend_file(cell, 5) == bs.backend_file(cell)
    assert bs.backend_file(cell, 100).endswith(f"backends/{cell}-k100/diskann.npz")
    assert f"--backend-file {bs.backend_file(cell, 100)} " in bs.aker_tune_cmd(cell, 0.01, 0.9, 100)
    assert f"--backend-file {bs.backend_file(cell)} " in bs.aker_tune_cmd(cell, 0.01, 0.9, 10)
    assert bs.aker_stamp(cell, 0.01, 100) != dict(bs.aker_stamp(cell, 0.01, 100), backend=None)
    assert "backend" not in bs.aker_stamp(cell, 0.01, 10)


def test_p03b_redoes_only_k100(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    mod = load("p03b-aker-k100")
    assert mod.cells("laion") == []
    assert mod.cells("spacev") == [("spacev-aker-0.99", 0.01)]
    names = [s[0] for s in mod.post("spacev", "spacev-aker-0.99", 0.01, 1)]
    assert names == ["build_aker", "spacev-aker-0.99_b0.01_tune_k100", "spacev-aker-0.99_b0.01_select_k100",
                     "spacev-aker-0.99_b0.01_aker_untimed_k100", "spacev-aker-0.99_b0.01_prox_untimed_k100"]
    assert all(e.endswith("_k100.json") or "_k100/" in e for e in mod.expected("spacev", "spacev-aker-0.99", 0.01))


def test_p16b_reruns_only_the_spacev_099_cell():
    mod = load("p16b-qvcache-rerun")
    assert mod.cells("spacev") == [("spacev-aker-0.99", 0.01)]
    assert mod.cells("triviaqa") == [] and mod.cells("laion") == [] and mod.cells("medrag") == []
    names = [s[0] for s in mod.post("spacev", "spacev-aker-0.99", 0.01, 4)]
    assert "spacev-aker-0.99_b0.01_final" in names and "spacev-aker-0.99_b0.01_k100_final" in names
    assert mod.RUN == "p04-qvcache"


def test_scaling_includes_the_10m_point_on_exact_labels_through_a_prefix_prep():
    cell = "spacev-aker-0.99-n10000000"
    assert (cell, 0.1) in bs.scale_cells() and bs.labels_of(cell) == "exact"
    ours = load("p17a-scale-ours")
    (name, sets), = ours.jobs("spacev", cell, 0.1, 8)
    cmd = common.run_command(sets)
    assert "--backend-file" not in cmd and "--core-shell-code sq" in cmd and f"online/{cell}" in cmd
    prep = load("p17-scale-prep10m")
    assert prep.cells("spacev") == [c for c in bs.scale_cells() if c[0].endswith("n10000000")] and len(prep.cells("spacev")) == 4
    assert prep.cells("laion") == []
    assert "scale_prep.py spacev-aker-0.99 10000000" in prep.post("spacev", cell, 0.1, 8)[0][1]
    assert [s[0] for s in load("p16-scale-prep").post("spacev", cell, 0.1, 8)] == [f"{cell}_prep"]


def test_timed_aker_sets_need_no_tuned_ef1_at_other_budgets():
    sets = common.base_sets("medrag-ip-100k", 0.0003, "/tmp/out", None, 1, design_ef1=True)
    assert any(s.startswith("core_ef1=") for s in sets)
