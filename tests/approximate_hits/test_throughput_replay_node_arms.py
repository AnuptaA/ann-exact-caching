"""throughput_replay: arms with different node counts run in one invocation (no DiskANN needed)."""
import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("simulations.approximate_hits.throughput_replay")
from simulations.approximate_hits import throughput_replay as tr


def fake_worker(info, qfile, jobs, done, dtype):
    done.put(("ready", 0, 0.0))
    while True:
        job = jobs.get()
        if job is None:
            return
        done.put(("bg" if job[0] < -1 else "done", job[0], time.perf_counter()))


class FakeDisk:
    def __init__(self, *args, **kwargs):
        pass

    def read(self):
        return None

    def delta(self, before):
        return {"backend_share": None, "device_gb": 0.0}


def test_node_arms_run_in_the_same_invocation(tmp_path, monkeypatch):
    np.savez(tmp_path / "streams.npz", trace=np.arange(400) % 50)
    np.save(tmp_path / "q.npy", np.zeros((50, 4), np.float32))
    w = SimpleNamespace(name="fake", stream="trace", prep_dir=tmp_path, node_cache=lambda: 7,
                        backend_info=lambda: {"L": 10, "W": 4, "n_db": 50})
    monkeypatch.setattr("simulations.approximate_hits.workloads.get", lambda name: w)
    monkeypatch.setattr(tr, "worker", fake_worker)
    monkeypatch.setattr(tr, "DiskShare", FakeDisk)
    timed = tmp_path / "ours.json"
    timed.write_text(json.dumps({"args": {"warmup": 0}, "timing": {"hit": [True, False] * 100, "dt_ms": [0.01] * 200}}))
    out = tmp_path / "out.json"
    argv = ["throughput_replay.py", "--workload", "fake", "--arm", "none", "--arm", f"ours@0.1={timed}",
            "--node-arm", "node@0.1=123", "--node-arm", "node@0.2=456", "--warm", "0", "--n", "200",
            "--clients", "2", "--backend-procs", "2", "--index-dir", str(tmp_path), "--device", "fake", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    tr.main()
    rows = {r["arm"]: r for r in json.loads(out.read_text())}
    assert set(rows) == {"none", "ours@0.1", "node@0.1", "node@0.2"}
    assert (rows["none"]["nodes"], rows["ours@0.1"]["nodes"]) == (7, 7)
    assert (rows["node@0.1"]["nodes"], rows["node@0.2"]["nodes"]) == (123, 456)
    assert all(r["qps"] > 0 for r in rows.values())


@pytest.mark.parametrize("timing", [
    {"every": 50, "hit": [True, False] * 100, "dt_ms": [0.01] * 200},
    {"every": 1, "hit": [True, False] * 20, "dt_ms": [0.01] * 40},
])
def test_replay_refuses_arms_that_do_not_cover_the_stream(tmp_path, monkeypatch, timing):
    np.savez(tmp_path / "streams.npz", trace=np.arange(400) % 50)
    w = SimpleNamespace(name="fake", stream="trace", prep_dir=tmp_path, node_cache=lambda: 7,
                        backend_info=lambda: {"L": 10, "W": 4, "n_db": 50})
    monkeypatch.setattr("simulations.approximate_hits.workloads.get", lambda name: w)
    arm = tmp_path / "ours.json"
    arm.write_text(json.dumps({"args": {"warmup": 0}, "timing": timing}))
    argv = ["throughput_replay.py", "--workload", "fake", "--arm", f"ours={arm}", "--warm", "0", "--n", "200",
            "--index-dir", str(tmp_path), "--device", "fake", "--out", str(tmp_path / "out.json")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="every request timed"):
        tr.main()


def test_replay_with_only_untimed_arms_does_not_crash(tmp_path, monkeypatch):
    np.savez(tmp_path / "streams.npz", trace=np.arange(400) % 50)
    np.save(tmp_path / "q.npy", np.zeros((50, 4), np.float32))
    w = SimpleNamespace(name="fake", stream="trace", prep_dir=tmp_path, node_cache=lambda: 7,
                        backend_info=lambda: {"L": 10, "W": 4, "n_db": 50})
    monkeypatch.setattr("simulations.approximate_hits.workloads.get", lambda name: w)
    monkeypatch.setattr(tr, "worker", fake_worker)
    monkeypatch.setattr(tr, "DiskShare", FakeDisk)
    out = tmp_path / "out.json"
    argv = ["throughput_replay.py", "--workload", "fake", "--arm", "none", "--warm", "0", "--n", "100",
            "--clients", "2", "--backend-procs", "2", "--index-dir", str(tmp_path), "--device", "fake", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    tr.main()
    assert [r["arm"] for r in json.loads(out.read_text())] == ["none"]
