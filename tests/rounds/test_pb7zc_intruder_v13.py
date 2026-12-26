"""pc1 to pc4: the intruder-count rounds (r11, r12, r13) and the linear-model arm (r03) on the v13 core."""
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

import common
import phase234lib as lib
import v6wrap

RULE = {"rc-diffusiondb": (250, 200), "spacev-aker-0.6": (128, 100), "medrag-ip-100k": (128, 100)}
TIMED = {"pb7zc1-v13-allshells": ("laion", "spacev"), "pb7zc2-v13-indexed": ("laion", "spacev", "medrag"), "pb7zc3-v13-scanfrac": ("laion",)}


@pytest.fixture
def env(tmp_path, monkeypatch):
    tuning = tmp_path / "tuning.json"
    tuning.write_text(json.dumps({"stage1": {"ef": 64}}))
    monkeypatch.setattr(common, "tuning_input", lambda *a, **k: str(tuning))
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 250 if "diffusion" in cell else 128)
    monkeypatch.setattr(common, "REPO", tmp_path)
    yield tmp_path
    v6wrap.restore()


def load(rnd):
    spec = importlib.util.spec_from_file_location("jobs_" + rnd.replace("-", "_"), REPO / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cell_of(name):
    return next(c for c in RULE if name.startswith(c))


def steps(mod, dataset, tmp_path):
    out = []
    for cell, budget in mod.cells(dataset):
        lat = tmp_path / mod.lat_file(cell)
        lat.parent.mkdir(parents=True, exist_ok=True)
        lat.write_bytes(b"x")
        out += [(name, cmd.split()) for name, cmd, *_ in mod.post(dataset, cell, budget, 4)]
    return out


@pytest.mark.parametrize("rnd", sorted(TIMED))
def test_timed_arms_run_final_v6_under_the_round_name(env, rnd):
    mod = load(rnd)
    assert mod.RUN == rnd
    for dataset in TIMED[rnd]:
        got = steps(mod, dataset, env)
        assert got
        for name, tokens in got:
            args = lib.parse(" ".join(tokens))
            assert args.abstain_restart and args.core_seq_build
            assert (args.R, args.max_ball_k) == RULE[cell_of(name)] and args.timing_every == 10
            assert f"/{rnd}/" in args.out


def test_round_arms_match_the_old_rounds(env):
    arms = {rnd: sorted(n for d in TIMED[rnd] for n, _ in steps(load(rnd), d, env)) for rnd in TIMED}
    assert arms["pb7zc1-v13-allshells"] == sorted(
        f"{c}_{a}_timed_s0" for c in ("rc-diffusiondb", "spacev-aker-0.6") for a in ("balls30", "all"))
    assert arms["pb7zc2-v13-indexed"] == sorted([
        "rc-diffusiondb_indexed_timed_s0", "spacev-aker-0.6_indexed_timed_s0",
        "medrag-ip-100k_balls30_timed_s0", "medrag-ip-100k_indexed_timed_s0"])
    assert arms["pb7zc3-v13-scanfrac"] == ["rc-diffusiondb_scan05_timed_s0", "rc-diffusiondb_scan10_timed_s0"]


def test_linear_arm_is_the_headline_settings_with_the_linear_model(env):
    mod = load("pb7zc4-v13-linear")
    seen = {}
    for dataset in ("spacev", "triviaqa", "laion", "medrag"):
        for cell, budget in mod.cells(dataset):
            jobs = mod.jobs(dataset, cell, budget, 4)
            assert [n for n, _ in jobs] == [f"{cell}_linear_s0"]
            for name, sets in jobs:
                args = lib.parse(common.run_command(sets))
                assert args.model == "linear" and args.abstain_restart and args.core_seq_build
                assert args.seed == 0 and f"/pb7zc4-v13-linear/{dataset}/" in args.out
            args = lib.parse(common.run_command(jobs[0][1]))
            seen[cell] = (budget, args.R, args.max_ball_k)
    assert seen["spacev-aker-0.6"] == (0.01, 128, 100)
    assert set(seen) == {"spacev-aker-0.6", "spacev-aker-0.99", "triviaqa-ip-0.6", "triviaqa-ip-0.99", "rc-diffusiondb", "medrag-ip-100k"}
    assert seen["medrag-ip-100k"][0] == 0.001


def test_names_sort_between_the_published_and_the_held_rounds():
    # laion and triviaqa2: after pb7z, before pb8; medrag: the dry sorts between p9zzm7a and p9zzm8
    for name in ("pb7zc1-v13-allshells", "pb7zc2-v13-indexed", "pb7zc3-v13-scanfrac", "pb7zc4-v13-linear"):
        assert "pb7z-dry-v13-caps" < name < "pb8-v13-captests"
        assert name > "p99zzsg-v13-latency099-newbudgets" and name > "p9zzm9-lance-v13"
    assert "p9zzm7a-captune-medrag-v13" < "p9zzm7b-dry-v13-intruder" < "p9zzm8-updates-tq-v13"
    assert "p9zzm7b-dry-v13-intruder" < "pb7zc2-v13-indexed"


HEADLINE_L = {"spacev-aker-0.6": 128, "spacev-aker-0.99": 100, "triviaqa-ip-0.6": 500, "triviaqa-ip-0.99": 500, "rc-diffusiondb": 250,
              "medrag-ip-100k": 128}
HEADLINE_RULE = {"spacev-aker-0.6": (128, 100), "spacev-aker-0.99": (100, 50), "triviaqa-ip-0.6": (250, 200), "triviaqa-ip-0.99": (250, 200),
                 "rc-diffusiondb": (250, 200), "medrag-ip-100k": (128, 100)}


def test_fixed_linear_round_uses_the_headline_r_and_cap_per_cell(env, monkeypatch):
    monkeypatch.setattr(common, "cell_search_list", lambda cell: HEADLINE_L[cell])
    mod = load("pb7zc5-v13-linear")
    seen = {}
    for dataset in ("spacev", "triviaqa", "laion", "medrag"):
        for cell, budget in mod.cells(dataset):
            jobs = mod.jobs(dataset, cell, budget, 4)
            assert [n for n, _ in jobs] == [f"{cell}_linear_s0"]
            args = lib.parse(common.run_command(jobs[0][1]))
            assert args.model == "linear" and args.seed == 0
            seen[cell] = (args.R, args.max_ball_k)
    assert seen == HEADLINE_RULE


def test_triviaqa2_copy_sorts_after_pb9_and_runs_the_same_jobs(env, monkeypatch):
    monkeypatch.setattr(common, "cell_search_list", lambda cell: HEADLINE_L[cell])
    assert "pb9-v13-captune-40k" < "pb9z-v13-linear-tq"
    a, b = load("pb7zc5-v13-linear"), load("pb9z-v13-linear-tq")
    assert b.RUN == "pb9z-v13-linear-tq" and b.cells("triviaqa") == a.cells("triviaqa")
    cell, budget = b.cells("triviaqa")[0]
    (_, sa), (_, sb) = a.jobs("triviaqa", cell, budget, 4)[0], b.jobs("triviaqa", cell, budget, 4)[0]
    assert [x for x in sa if "pb7zc5" not in x] == [x for x in sb if "pb9z" not in x]


HEADLINE = {  # cell: (headline round, its dataset)
    "spacev-aker-0.6": "p94c-v6-headline-v13", "spacev-aker-0.99": "p99zzsa-v13-headline099", "rc-diffusiondb": "pb1-v6-headline",
    "medrag-ip-100k": "p9zzm1-headline-v13", "triviaqa-ip-0.6": "p9zle-headline-v13-tq", "triviaqa-ip-0.99": "p9zle-headline-v13-tq"}
DATASET_OF = {"spacev-aker-0.6": "spacev", "spacev-aker-0.99": "spacev", "rc-diffusiondb": "laion", "medrag-ip-100k": "medrag",
              "triviaqa-ip-0.6": "triviaqa", "triviaqa-ip-0.99": "triviaqa"}
# options a round changes on purpose (the arm itself, the timing, the output folder)
ARM_OPTIONS = {"out", "shell_scope", "shell_balls", "shell_scan_frac", "timing_compose", "timing_every", "core_threads", "model"}


def headline_args(cell, monkeypatch):
    """Options of the decision-budget, seed-0 run of the cell's headline round."""
    for key in ("base_sets", "run_command"):
        monkeypatch.setattr(common, key, getattr(common, key))
    rnd = load(HEADLINE[cell])
    dataset = DATASET_OF[cell]
    budget = dict(rnd.cells(dataset))[cell] if isinstance(rnd.cells(dataset)[0], tuple) and False else None
    for c, b in rnd.cells(dataset):
        if c == cell:
            budget = b
            break
    name, sets = next((n, s) for n, s in rnd.jobs(dataset, cell, budget, 4) if n.endswith("_s0"))
    args = vars(lib.parse(common.run_command(sets)))
    v6wrap.restore()
    return args


def covered_args(rnd, monkeypatch):
    """cell -> {arm: options} of the round's runs on every machine it covers."""
    out = {}
    for key in ("base_sets", "run_command"):
        monkeypatch.setattr(common, key, getattr(common, key))
    mod = load(rnd)
    for dataset in ("spacev", "triviaqa", "laion", "medrag"):
        for cell, budget in mod.cells(dataset):
            if hasattr(mod, "post"):
                lat = Path(common.REPO) / mod.lat_file(cell)
                lat.parent.mkdir(parents=True, exist_ok=True)
                lat.write_bytes(b"x")
                runs = [(n, c) for n, c, *_ in mod.post(dataset, cell, budget, 4)]
            else:
                runs = [(n, common.run_command(s)) for n, s in mod.jobs(dataset, cell, budget, 4)]
            for name, cmd in runs:
                out[(cell, name)] = vars(lib.parse(cmd))
    v6wrap.restore()
    return out


@pytest.mark.parametrize("rnd", ["pb7zd1-v13-allshells", "pb7zd2-v13-indexed", "pb7zd3-v13-scanfrac", "pb7zd4-v13-linear",
                                 "pb9z-v13-linear-tq", "pb7zc5-v13-linear"])
def test_every_covered_cell_uses_the_headline_labels_r_and_cap(env, monkeypatch, rnd):
    monkeypatch.setattr(common, "cell_search_list", lambda cell: HEADLINE_L[cell])
    runs = covered_args(rnd, monkeypatch)
    assert runs
    for (cell, name), got in runs.items():
        want = headline_args(cell, monkeypatch)
        assert got["backend_file"] == want["backend_file"], (rnd, name)
        assert (got["R"], got["max_ball_k"]) == (want["R"], want["max_ball_k"]), (rnd, name)
        differ = {k for k in set(got) | set(want) if got.get(k) != want.get(k)} - ARM_OPTIONS
        assert not differ, (rnd, name, {k: (got.get(k), want.get(k)) for k in differ})
