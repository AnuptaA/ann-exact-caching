"""final-v6 preset: abstention restart on, R and max_ball_k from the tuned search list."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent.parent
os.environ["RECAL_REPO"] = str(REPO)

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")
sys.path.insert(0, str(REPO / "scripts" / "rounds"))

import common
from simulations.approximate_hits import online_sim
from simulations.approximate_hits.deep_rule import DEEP_CAP, EXACT_DEEP, MENU, deep_rule
from simulations.approximate_hits.presets import FINAL, FINAL_V6, PRESETS

# Tuned DiskANN search list of each cell (diskann.json of its backend, p01e base step).
TUNED_L = {
    "spacev-aker-0.6": 128,
    "spacev-aker-0.99": 100,
    "triviaqa-ip-0.6": 1250,
    "triviaqa-ip-0.99": 1250,
    "rc-diffusiondb": 512,
    "medrag-ip-100k": 128,
}
EXPECTED = {
    "spacev-aker-0.6": (128, 100),
    "spacev-aker-0.99": (100, 50),
    "triviaqa-ip-0.6": (250, 200),
    "triviaqa-ip-0.99": (250, 200),
    "rc-diffusiondb": (250, 200),
    "medrag-ip-100k": (128, 100),
}


@pytest.mark.parametrize("search_list, expected", [(100, (100, 50)), (128, (128, 100)), (200, (200, 100)), (250, (250, 200)),
                                                  (512, (250, 200)), (1250, (250, 200))])
def test_deep_rule(search_list, expected):
    assert deep_rule(search_list) == expected


def test_ball_size_is_always_below_r():
    for search_list in range(11, 2000):
        r, kmax = deep_rule(search_list)
        assert r <= search_list and r <= DEEP_CAP and kmax < r and kmax in MENU


def test_rule_rejects_a_list_without_a_smaller_ball():
    with pytest.raises(ValueError):
        deep_rule(10)


def test_menu_is_the_simulators_ball_sizes():
    assert MENU == online_sim.K_VALUES


def test_final_v6_is_final_plus_the_restart():
    assert FINAL_V6 == dict(FINAL, abstain_restart=True, core_seq_build=True)
    assert "abstain_restart" not in FINAL
    assert PRESETS["final"] is FINAL
    args = vars(online_sim.make_parser().parse_args(["--preset", "final-v6"]))
    assert args["abstain_restart"] is True
    assert vars(online_sim.make_parser().parse_args(["--preset", "final"]))["abstain_restart"] is False
    assert online_sim.DEFAULT_PRESET == "final"


def test_run_command_carries_the_flag():
    cmd = common.run_command(["preset=final-v6", "R=250", "max_ball_k=200"])
    assert "--abstain-restart" in cmd and "--max-ball-k 200" in cmd.replace("=", " ")


@pytest.mark.parametrize("cell", sorted(EXPECTED))
def test_cell_values_follow_from_the_tuned_list(cell, monkeypatch):
    monkeypatch.setattr(common, "cell_search_list", lambda c: TUNED_L[c])
    assert common.deep_for(cell) == EXPECTED[cell]


def test_exact_and_lance_keep_the_fixed_pair(monkeypatch):
    monkeypatch.setattr(common, "cell_search_list", lambda c: 1250)
    assert common.deep_for("triviaqa-ip-0.6", backend="lance") == EXACT_DEEP == (100, 50)
    assert common.deep_for("triviaqa-ip-0.6", backend="exact") == (100, 50)


def sets_of(cell, **kw):
    return common.v6_sets(cell, 0.01, Path("/tmp/out"), design_ef1=True, **kw)


def test_v6_sets(monkeypatch):
    monkeypatch.setattr(common, "cell_search_list", lambda c: TUNED_L[c])
    s = sets_of("triviaqa-ip-0.6")
    assert s[0] == "preset=final-v6" and "R=250" in s and "max_ball_k=200" in s
    s = sets_of("spacev-aker-0.6")
    assert "R=128" in s and "max_ball_k=100" in s
    s = sets_of("triviaqa-ip-0.6", labels=False)
    assert "R=100" in s and "max_ball_k=50" in s and not any(x.startswith("backend_file=") for x in s)
    s = sets_of("triviaqa-ip-0.6", backend="lance")
    assert "R=100" in s and "max_ball_k=50" in s


def test_legacy_base_sets_are_unchanged():
    s = common.base_sets("triviaqa-ip-0.6", 0.01, Path("/tmp/out"), design_ef1=True)
    assert "R=100" in s and "max_ball_k=50" in s
    s = common.base_sets("rc-diffusiondb", 0.01, Path("/tmp/out"), design_ef1=True, deep=(250, 200))
    assert "R=250" in s and "max_ball_k=200" in s
