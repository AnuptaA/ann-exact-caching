"""The cutoff diagnostic only logs: select_weighted and a whole run give the same result with and without it."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import numpy as np
import pytest

pytest.importorskip("simulations.approximate_hits.cachecore")

import fixture_v9 as fx
from simulations.approximate_hits.threshold_selection import select_weighted


def grid_of(s):
    return np.sort(np.quantile(s, np.linspace(0, 1, 60)))[::-1]


def case(seed, p_good, n=600):
    rng = np.random.default_rng(seed)
    s = rng.random(n)
    y = np.clip(rng.normal(p_good, 0.1, n), 0, 1)
    return s, y, np.ones(n), grid_of(s)


@pytest.mark.parametrize("min_neff", [0.0, 20.0, 100.0, 1e9])
@pytest.mark.parametrize("p_good", [0.5, 0.88, 0.97])
def test_select_weighted_is_unchanged_by_diag(p_good, min_neff):
    s, y, w, grid = case(1, p_good)
    for start in (None, float(np.median(s))):
        base = select_weighted(s, y, w, grid, 0.9, 0.05, start=start, min_neff=min_neff)
        diag = {}
        assert select_weighted(s, y, w, grid, 0.9, 0.05, start=start, min_neff=min_neff, diag=diag) == base
        assert (diag["why"] == "defined") == (base is not None)


def test_why_names_the_failing_condition():
    s, y, w, grid = case(2, 0.5)
    d = {}
    assert select_weighted(s, y, w, grid, 0.9, 0.05, min_neff=1e9, diag=d) is None
    assert d["why"] == "ess_none_testable" and d["n_tested"] == 0
    d = {}
    assert select_weighted(s, y, w, grid, 0.9, 0.05, min_neff=0.0, diag=d) is None
    assert d["why"] == "lcb"
    d = {}
    assert select_weighted(s, y, w, grid, 0.9, 0.05, min_neff=100.0, diag=d) is None
    assert d["why"] == "lcb_and_ess" and d["n_skipped_before"] > 0 and d["first_ess"] >= 100.0
    s, y, w, grid = case(3, 0.97)
    d = {}
    assert select_weighted(s, y, w, grid, 0.9, 0.05, min_neff=100.0, diag=d) is not None
    assert d["why"] == "defined"


def strip(log):
    return [{k: v for k, v in e.items() if k not in ("cutoff_diag", "ex_wall_s")} for e in log]


def test_a_run_is_identical_with_and_without_the_diagnostic():
    _, on = fx.run_sim("core_static", ["--min-neff", "20"])
    _, off = fx.run_sim("core_static", ["--min-neff", "20", "--no-cutoff-diag"])
    assert all("cutoff_diag" in e for e in on["log"])
    assert not any("cutoff_diag" in e for e in off["log"])
    for key in ("log", "og_log"):
        a, b = strip(on[key]), strip(off[key])
        assert a == b, key
    assert [{k: v for k, v in e.items() if k != "s"} for e in on["events"]] == [{k: v for k, v in e.items() if k != "s"} for e in off["events"]]
    whys = {(e["cutoff_diag"] or {}).get("why") for e in on["log"]}
    assert whys <= {None, "defined", "lcb", "lcb_and_ess", "ess_none_testable", "no_labels", "lt2_labels"}
    for e in on["log"]:
        if e["cutoff_diag"] is not None:
            assert (e["cutoff_diag"]["why"] == "defined") == (e["lambda_next"] is not None)
    for e in on["log"]:
        d = e["cutoff_diag"]
        if d is not None and "pass_at_T" in d:
            assert d["pass_at_T"] == (d["lam_at_T"] is not None)
            if e["aim"] <= 0.9 + 1e-12 and e["lambda_next"] is not None:
                assert d["pass_at_T"]
