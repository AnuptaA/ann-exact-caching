import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import numpy as np
import pytest

pytest.importorskip("simulations.approximate_hits.cachecore")

import fixture_v9 as fx
from simulations.approximate_hits import online_sim


def test_default_has_no_shell_ablation():
    args = online_sim.make_parser().parse_args(["--preset", "v9"])
    assert args.no_shells is False
    sim, res = fx.run_sim("core_static", ["--min-neff", "20"])
    assert sim.cache.feat_stats is None
    assert not any("intruder_feature" in b for b in res["log"])
    assert max(b["p"] for b in res["log"]) > 0


def test_no_shells_arm_has_no_sample_and_a_constant_feature():
    sim, res = fx.run_sim("core_static", ["--min-neff", "20", "--no-shells"])
    assert {b["p"] for b in res["log"]} == {0.0}
    feat = res["log"][-1]["intruder_feature"]
    assert len(feat["distinct"]) == 1 and feat["min"] == feat["max"] == feat["distinct"][0]
    assert feat["min"] == pytest.approx(np.log1p(1e4))
    assert sum(b["served"] for b in res["log"]) > 0
