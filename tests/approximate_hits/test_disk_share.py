import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from simulations.approximate_hits import throughput_replay as tr


def io(share, gb=1.0):
    return {"device_gb": gb, "backend_gb": gb * (share or 0), "backend_share": share}


def test_share_below_threshold_is_invalid():
    assert not tr.share_is_valid(io(0.5))
    assert tr.share_is_valid(io(0.95))


def test_tiny_traffic_and_unmeasurable_share_are_valid():
    assert tr.share_is_valid(io(0.1, gb=0.01))
    assert tr.share_is_valid(io(None))


def test_missing_device_is_invalid():
    assert not tr.share_is_valid(None)


@pytest.mark.skipif(not Path("/sys/dev/block").exists(), reason="Linux only")
def test_device_of_names_a_block_device_in_diskstats():
    name = tr.device_of(Path(__file__))
    assert name in {line.split()[2] for line in open("/proc/diskstats")}
