import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "rounds"))
import common  # noqa: E402


def test_timed_blocks_are_disjoint_and_four_cores():
    seen = set()
    for arm in common.TIMED_BLOCKS:
        cores = set(common.block_cores(arm))
        assert len(cores) == 4
        assert not cores & seen
        seen |= cores


def test_pin_command_puts_taskset_before_interpreter(monkeypatch):
    monkeypatch.delenv("RECAL_BLOCK_AKER", raising=False)
    cmd = f"PYTHONPATH=. X=1 {common.PY} run.py --a 1"
    pinned = common.pin_command(cmd, "aker")
    assert pinned == f"PYTHONPATH=. X=1 taskset -c 8-11 {common.PY} run.py --a 1"


def test_block_override(monkeypatch):
    monkeypatch.setenv("RECAL_BLOCK_NODE", "2-5")
    assert common.block_cores("node") == [2, 3, 4, 5]

