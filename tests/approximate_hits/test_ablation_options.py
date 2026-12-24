import numpy as np
import pytest

pytest.importorskip("simulations.approximate_hits.cachecore")

import fixture_v9 as fx

ABLATIONS = {
    "mini": ["--mini-cache-share", "0.02"],
    "nodebt": ["--debt-budget", "0", "--no-debt-auto"],
    "noadmit": ["--og-admit-all", "0"],
    "noshell": ["--f", "1.0"],
    "k20": ["--max-ball-k", "20"],
    "nocal": ["--freeze-lambda-at", "-1"],
}


def hits(extra=()):
    log = fx.run_sim("core_static", extra)[1]["log"]
    return sum(b["served"] for b in log), [b["lambda"] for b in log]


def test_default_run_is_unchanged_by_the_new_options():
    base = fx.run("core_static")
    same = fx.run("core_static", ["--n-balls", "3", "--freeze-lambda-at", "0"])
    assert base == same


@pytest.mark.parametrize("name", ["mini", "nodebt", "noshell", "nocal"])
def test_each_ablation_runs_and_changes_the_run(name):
    assert fx.run("core_static", ABLATIONS[name]) != fx.run("core_static")


def test_no_recalibration_keeps_the_warmup_cutoff():
    _, lam = hits(ABLATIONS["nocal"])
    post = [x for x in lam if x is not None]
    assert len(set(post)) == 1


@pytest.mark.parametrize("n", [2, 6])
def test_other_numbers_of_score_balls_run(n):
    _, res = fx.run_sim("core_static", ["--n-balls", str(n)])
    assert sum(b["served"] for b in res["log"]) > 0


@pytest.mark.parametrize("name", ["noadmit", "k20"])
def test_admission_and_ball_size_ablations_run(name):
    # the 400-entry fixture has no free memory and no large balls, so these two cannot change it
    _, res = fx.run_sim("core_static", ABLATIONS[name])
    assert sum(b["served"] for b in res["log"]) > 0


def test_no_calibration_serves_at_the_predicted_recall_threshold():
    _, res = fx.run_sim("core_static", ["--uncalibrated"])
    lam = {b["lambda"] for b in res["log"] if b["lambda"] is not None}
    assert len(lam) == 1 and lam.pop() == pytest.approx(np.log(0.9 / 0.1))
    assert fx.run("core_static", ["--uncalibrated"]) != fx.run("core_static")


def test_oracle_serve_keeps_mean_recall_at_the_target():
    _, res = fx.run_sim("core_static", ["--oracle-serve"])
    served = sum(b["served"] for b in res["log"])
    assert served > 0
    assert sum(b["served_retention_sum"] for b in res["log"]) / served >= 0.9


def test_best_ball_only_serving_changes_the_answers_and_still_serves():
    _, res = fx.run_sim("core_static", ["--core-serve-balls", "1"])
    assert sum(b["served"] for b in res["log"]) > 0
    assert fx.run("core_static", ["--core-serve-balls", "1"]) != fx.run("core_static")
