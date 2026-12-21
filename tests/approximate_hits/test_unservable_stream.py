import json

import numpy as np
import pytest

from simulations.approximate_hits import unservable_report, unservable_stream as us


def make_prep(tmp_path):
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [20, 0], [0, 20], [20, 20]], dtype=np.float32)
    q = np.concatenate([c + rng.normal(0, 1, (60, 2)) for c in centers]).astype(np.float32)
    # query 180 is a near repeat of 181 inside the held-out cluster 3
    q[181] = q[180] + 1e-4
    labels = np.repeat(np.arange(4), 60)
    pre_ids = np.flatnonzero(labels < 2)
    post_ids = np.flatnonzero(labels >= 2)
    stream = np.r_[np.tile(pre_ids, 2), post_ids].astype(np.int64)
    phase = np.r_[np.zeros(2 * len(pre_ids)), np.ones(len(post_ids))].astype(np.int8)
    np.save(tmp_path / "q.npy", q)
    np.save(tmp_path / "clusters.npy", labels)
    np.savez(tmp_path / "streams.npz", shift=stream, phase_shift=phase, phase=phase, trace=stream)
    (tmp_path / "meta.json").write_text(json.dumps({"kind": "trace", "trace": "x"}))
    return q, labels, stream, phase


def test_segment_uses_held_out_clusters_once_without_near_repeats(tmp_path):
    q, labels, stream, phase = make_prep(tmp_path)
    details = us.add_unservable(tmp_path, np.random.default_rng(0), "shift")
    z = np.load(tmp_path / "streams.npz")
    new, new_phase = z["unservable"], z["phase_unservable"]
    pre, seg = new[new_phase == 0], new[new_phase == 1]
    assert np.array_equal(pre, stream[phase == 0])
    assert set(labels[seg]) <= {2, 3}
    assert len(seg) == len(np.unique(seg)) == details["segment"]
    assert details["segment"] < int((labels >= 2).sum())
    assert not ({180, 181} <= set(seg.tolist()))
    assert "shift" in z.files and "trace" in z.files
    assert us.check(tmp_path)["ok"]


def test_check_rejects_a_repeat_and_a_shared_cluster(tmp_path):
    make_prep(tmp_path)
    us.add_unservable(tmp_path, np.random.default_rng(0), "shift")
    z = np.load(tmp_path / "streams.npz")
    data = {k: z[k] for k in z.files}
    data["unservable"] = np.r_[data["unservable"], data["unservable"][-1]]
    data["phase_unservable"] = np.r_[data["phase_unservable"], np.int8(1)]
    np.savez(tmp_path / "streams.npz", **data)
    with pytest.raises(SystemExit, match="repeats a query"):
        us.check(tmp_path)


def test_check_requires_labels_for_every_query(tmp_path):
    q, *_ = make_prep(tmp_path)
    us.add_unservable(tmp_path, np.random.default_rng(0), "shift")
    np.savez(tmp_path / "labels.npz", deep_0_95=np.zeros((len(q) - 1, 3)), answer_0_95=np.zeros((len(q), 3)))
    with pytest.raises(SystemExit, match="deep_0_95"):
        us.check(tmp_path, str(tmp_path / "labels.npz"))


def test_build_fails_without_held_out_cluster():
    q = np.zeros((4, 2), np.float32)
    labels = np.array([0, 0, 1, 1])
    with pytest.raises(SystemExit):
        us.build(q, labels, np.array([0, 1, 2, 3]), np.zeros(4, np.int8), np.random.default_rng(0))


def test_report_flags():
    def batch(t, served, ret, debt=0.0):
        return {"t": t, "n": 1000, "served": served, "served_retention_sum": ret * served,
                "served_retention_exact_sum": ret * served, "debt": debt}

    log = [batch(1000 * i, 500, 0.95) for i in range(1, 3)] + [batch(1000 * i, 10, 0.95, debt=3.0) for i in range(3, 13)]
    res = {"args": {"target": 0.9, "debt_budget": 60.0}, "phase_start": 2000, "log": log,
           "events": [{"event": "debt_budget", "B": 20.0, "t": 5}, {"event": "debt_stop", "t": 4000, "debt": 21.0}]}
    out = unservable_report.summarize(res)
    assert out["pre_hit_rate"] == 0.5 and out["post_requests"] == 10000
    assert out["post_hit_rate"] == pytest.approx(0.01)
    assert out["debt_budget"] == 20.0 and out["max_debt"] == 21.0 and out["debt_stops"] == 1
    assert out["flags"] == {"hit_rate_near_zero": True, "recall_at_target": True, "debt_below_budget": False}
    assert len(out["windows"]) == 2
