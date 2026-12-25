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
TIMED = {"pc1-v13-allshells": ("laion", "spacev"), "pc2-v13-indexed": ("laion", "spacev", "medrag"), "pc3-v13-scanfrac": ("laion",)}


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
    assert arms["pc1-v13-allshells"] == sorted(
        f"{c}_{a}_timed_s0" for c in ("rc-diffusiondb", "spacev-aker-0.6") for a in ("balls30", "all"))
    assert arms["pc2-v13-indexed"] == sorted([
        "rc-diffusiondb_indexed_timed_s0", "spacev-aker-0.6_indexed_timed_s0",
        "medrag-ip-100k_balls30_timed_s0", "medrag-ip-100k_indexed_timed_s0"])
    assert arms["pc3-v13-scanfrac"] == ["rc-diffusiondb_scan05_timed_s0", "rc-diffusiondb_scan10_timed_s0"]


def test_linear_arm_is_the_headline_settings_with_the_linear_model(env):
    mod = load("pc4-v13-linear")
    seen = {}
    for dataset in ("spacev", "triviaqa", "laion", "medrag"):
        for cell, budget in mod.cells(dataset):
            jobs = mod.jobs(dataset, cell, budget, 4)
            assert [n for n, _ in jobs] == [f"{cell}_linear_s0", f"{cell}_linear_s1"]
            for name, sets in jobs:
                args = lib.parse(common.run_command(sets))
                assert args.model == "linear" and args.abstain_restart and args.core_seq_build
                assert args.seed in (0, 1) and f"/pc4-v13-linear/{dataset}/" in args.out
            args = lib.parse(common.run_command(jobs[0][1]))
            seen[cell] = (budget, args.R, args.max_ball_k)
    assert seen["spacev-aker-0.6"] == (0.01, 128, 100)
    assert set(seen) == {"spacev-aker-0.6", "spacev-aker-0.99", "triviaqa-ip-0.6", "triviaqa-ip-0.99", "rc-diffusiondb", "medrag-ip-100k"}
    assert seen["medrag-ip-100k"][0] == 0.001


def test_names_sort_after_every_published_round():
    names = ["pc0-dry-v13-intruder", "pc1-v13-allshells", "pc2-v13-indexed", "pc3-v13-scanfrac", "pc4-v13-linear"]
    assert names == sorted(names)
    assert min(names) > "pb9-v13-captune-40k" and min(names) > "p99zzsg-v13-latency099-newbudgets"
