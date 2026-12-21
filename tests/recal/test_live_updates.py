import argparse
import json
import sys

import numpy as np
import pytest

from recal import sim
from recal.backend import ExactBackend
from recal.update_schedule import build_schedule
from tests.recal.test_aker_records import FakeAker, load_driver
from tests.recal.test_prep_convert import make_prep, world  # noqa: F401  (fixture)
from workloads.q1 import shifts


class MockLive(ExactBackend):
    """An exact backend over the vectors present at the start, logging searches and data-change events."""

    def __init__(self, db, present):
        super().__init__(db[present], np.flatnonzero(present))
        self.search_kinds, self.events = [], []

    def search(self, queries, depth, kind="serve"):
        self.search_kinds.append(kind)
        return super().search(queries, depth, kind)

    def insert(self, ids, vectors):
        self.events += [("insert", int(i)) for i in ids]
        super().insert(ids, vectors)

    def delete(self, ids):
        self.events += [("delete", int(i)) for i in ids]
        super().delete(ids)


class UpdatingFakeAker(FakeAker):
    def write(self, key, vec):
        return 0.0

    def delete(self, key):
        return 0.0


@pytest.fixture
def update_prep(world, tmp_path):  # noqa: F811
    import shutil
    from recal import prep_convert
    prep = tmp_path / "prep"
    shutil.copytree(make_prep(world), prep)
    vc = shifts.assign(world["base"], world["centroids"])
    schedule = build_schedule(vc, np.ones(8), 0.05, 450, 1500, "uniform", seed=2)
    prep_convert.convert_updates(prep, schedule, world["base"], depth=500)
    present = schedule["initial"]
    return prep, world, present


def recal_events(update_prep, tmp_path, monkeypatch):
    prep, world, present = update_prep
    live = MockLive(world["base"], present)
    monkeypatch.setattr(sim, "make_backend", lambda kind, *a, **k: live)
    args = sim.parser().parse_args(["--prep", str(prep), "--stream", "abrupt", "--k", "5", "--backend", "pgvector",
                                    "--pg-dsn", "mock", "--budget", "0.6", "--history", "3000", "--min-ess", "30",
                                    "--updates", str(prep / "updates.npz"), "--strict-modes", "--out", str(tmp_path / "o")])
    out = sim.run(args)
    return live, out


def test_recal_sends_misses_and_events_to_the_live_backend(update_prep, tmp_path, monkeypatch):
    live, out = recal_events(update_prep, tmp_path, monkeypatch)
    assert out["backend"] == "pgvector" and out["mode"] == "deployable"
    assert "miss" in live.search_kinds and live.events and out["within_M"]


def test_every_update_job_line_carries_its_own_clone_dsn():
    from recal import matrix
    cfg = json.loads(open("experiments/matrix.json").read())
    jobs = matrix.cell_jobs(cfg, {"q1_budgets": [0.001], "standin_5pct": 0.0003})[0]["q4"]
    updates = [j.line for j in jobs if j.kind == "update"]
    assert len(updates) == 30 and all("--backend pgvector --pg-dsn @$PG_CLONES/" in x for x in updates)
    dsns = {x.split("--pg-dsn @")[1].split(" ")[0] for x in updates}
    assert len(dsns) == 30
