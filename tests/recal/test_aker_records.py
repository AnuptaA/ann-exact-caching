import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from recal import records as rec

ROOT = Path(__file__).resolve().parents[2]


def load_driver():
    path = ROOT / "simulations/approximate_hits/aker_real/eval_aker_real.py"
    spec = importlib.util.spec_from_file_location("eval_aker_real_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeAker:
    """Hits on a query id seen before (exact), misses otherwise."""

    def __init__(self, *args):
        self.cache = {}
        self.inserted = 0

    def lookup(self, key, vec):
        if key in self.cache:
            return 1, self.cache[key], 1e-6, 0.0
        return 0, None, 1e-6, 0.0

    def insert(self, key, vec, nid, nvec):
        self.cache[key] = nid
        self.inserted += len(nid)
        return True, 1e-6

    def status(self):
        n = len(self.cache)
        pool_mb = self.inserted * (48 + 4 * 3) / 1e6
        return f"  Total entries: {n}\n  Physical entries: {n}\n    Pool: {pool_mb:.6f} MB\n"

    def close(self):
        pass

    def process(self):
        return 0.0


class FakeWorld:
    ev = None
    present = None
    live = None
    recall_measured = 1.0

    def __init__(self, rows):
        self.rows = rows

    def truth(self, qi, n):
        return self.rows[qi][:n]

    def answer(self, qi, n):
        return self.rows[qi][:n]

    def events(self, i):
        return None, None


def make_esci_prep(tmp_path):
    from recal.backend import ExactBackend
    from tests.recal.test_system import make_stream, make_world
    rng, data, centers = make_world(seed=5, n=1500)
    stream = make_stream(rng, centers, 2400, repeat_share=0.3)
    uniq, inverse = np.unique(np.stack(stream), axis=0, return_inverse=True)
    uniq = uniq.astype(np.float32)
    esci = tmp_path / "esci"
    esci.mkdir()
    np.save(esci / "esci_db1500_s42.npy", data)
    np.save(esci / "esci_queries.npy", uniq)
    prep = tmp_path / "prep"
    prep.mkdir()
    np.save(prep / "top500.npy", ExactBackend(data).search(uniq, 100)[0].astype(np.int32))
    np.savez(prep / "streams.npz", random=inverse.astype(np.int64).ravel())
    (prep / "meta.json").write_text('{"kind": "esci", "n_db": 1500}')
    return prep, esci, len(inverse)


def make_esci_prep(tmp_path):
    from recal.backend import ExactBackend
    from tests.recal.test_system import make_stream, make_world
    rng, data, centers = make_world(seed=5, n=1500)
    stream = make_stream(rng, centers, 2400, repeat_share=0.3)
    uniq, inverse = np.unique(np.stack(stream), axis=0, return_inverse=True)
    uniq = uniq.astype(np.float32)
    esci = tmp_path / "esci"
    esci.mkdir()
    np.save(esci / "esci_db1500_s42.npy", data)
    np.save(esci / "esci_queries.npy", uniq)
    prep = tmp_path / "prep"
    prep.mkdir()
    np.save(prep / "top500.npy", ExactBackend(data).search(uniq, 100)[0].astype(np.int32))
    np.savez(prep / "streams.npz", random=inverse.astype(np.int64).ravel())
    (prep / "meta.json").write_text('{"kind": "esci", "n_db": 1500}')
    return prep, esci, len(inverse)


