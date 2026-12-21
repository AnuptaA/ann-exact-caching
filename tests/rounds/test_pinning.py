import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "rounds"))
import common  # noqa: E402


def fake_sysfs(tmp_path, pairs):
    for cpu, siblings in pairs.items():
        topo = tmp_path / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True)
        (topo / "thread_siblings_list").write_text(siblings + "\n")


def core_of(cpu, groups):
    return next(i for i, group in enumerate(groups) if cpu in group)


def test_blocks_have_four_cpus_on_whole_physical_cores_no_sharing(monkeypatch):
    monkeypatch.setattr(common, "SYSFS_CPU", Path("/nonexistent"))
    groups = common.sibling_groups()
    owner = {}
    for arm in common.TIMED_BLOCKS:
        cpus = common.block_cores(arm)
        assert len(cpus) == 4
        cores = {core_of(c, groups) for c in cpus}
        assert len(cores) == 2
        for core in cores:
            assert owner.setdefault(core, arm) == arm
            assert set(groups[core]) <= set(cpus)


def test_default_blocks_on_the_instance_layout(monkeypatch):
    for arm in common.TIMED_BLOCKS:
        monkeypatch.delenv(f"RECAL_BLOCK_{arm.upper()}", raising=False)
    monkeypatch.setattr(common, "SYSFS_CPU", Path("/nonexistent"))
    assert common.block_spec("recal") == "0,1,16,17"
    assert common.block_spec("node") == "10,11,26,27"


def test_sibling_groups_read_from_sysfs(monkeypatch, tmp_path):
    fake_sysfs(tmp_path, {0: "0,4", 4: "0,4", 1: "1,5", 5: "1,5", 2: "2-3", 3: "2-3"})
    monkeypatch.setattr(common, "SYSFS_CPU", tmp_path)
    assert common.sibling_groups() == [(0, 4), (1, 5), (2, 3)]


def test_pin_command_puts_taskset_before_interpreter(monkeypatch):
    monkeypatch.delenv("RECAL_BLOCK_AKER", raising=False)
    monkeypatch.setattr(common, "SYSFS_CPU", Path("/nonexistent"))
    cmd = f"PYTHONPATH=. X=1 {common.PY} run.py --a 1"
    pinned = common.pin_command(cmd, "aker")
    assert pinned == f"PYTHONPATH=. X=1 taskset -c 4,5,20,21 {common.PY} run.py --a 1"


def test_block_override(monkeypatch):
    monkeypatch.setenv("RECAL_BLOCK_NODE", "2-5")
    assert common.block_cores("node") == [2, 3, 4, 5]
