"""The default options reproduce v9: the current code on small worlds equals the result recorded from the v9 reference commit 6004cbf,
and --preset v9 is the same configuration as the explicit options."""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent.parent))

import pytest

import fixture_v9 as fx

GOLDEN = json.loads((Path(__file__).parent / "golden" / "v9_small.json").read_text())


def _core():
    return pytest.importorskip("simulations.approximate_hits.cachecore")


@pytest.mark.parametrize("variant", ["core_static", "core_update"])
def test_core_run_matches_reference(variant):
    _core()
    assert fx.run(variant) == GOLDEN[variant]


def test_python_run_matches_reference():
    _core()    # the golden was recorded with the core environment's numpy; another build rounds differently
    assert fx.run("python_static") == GOLDEN["python_static"]


def test_preset_equals_explicit_options():
    from simulations.approximate_hits import online_sim as osim
    cell = ["--R", "100", "--budget", "0.1", "--batch", "500", "--cal-span", "2000"]
    a = vars(osim.make_parser().parse_args(["--preset", "v9"] + cell))
    b = vars(osim.make_parser().parse_args(["--preset", "none"] + fx.V9_CLI + cell))
    a.pop("preset")
    b.pop("preset")
    assert a == b


def test_explicit_option_overrides_preset():
    from simulations.approximate_hits import online_sim as osim
    a = osim.make_parser().parse_args(["--preset", "v9", "--shell-balls", "30"])
    assert a.shell_balls == 30 and a.method == "ogreedy"


def test_rerun_command_round_trips():
    from simulations.approximate_hits import online_sim as osim
    from simulations.approximate_hits.rerun_cmd import command
    a = vars(osim.make_parser().parse_args(["--preset", "v9", "--budget", "0.01"]))
    cmd = command(a)
    argv = cmd.split("online_sim.py ", 1)[1].split()
    b = vars(osim.make_parser().parse_args(argv))
    a.pop("preset")
    b.pop("preset")
    assert b == a
