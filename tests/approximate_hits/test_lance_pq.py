import numpy as np
import pytest

from simulations.approximate_hits import lance_pq
from simulations.approximate_hits.hit_table_aug5 import load_pq


def test_chunk_offsets_cover_the_dimension_and_drop_padding():
    offs = lance_pq.chunk_offsets(100, 28, 112)
    assert offs[0] == 0 and offs[-1] == 100 and len(offs) - 1 == 25
    assert (np.diff(offs) == 4).all()
    assert len(lance_pq.chunk_offsets(768, 196, 784)) - 1 == 192


def test_pq_files_load_and_reconstruct(tmp_path):
    rng = np.random.default_rng(0)
    db = rng.normal(size=(3000, 20)).astype(np.float32)
    info = lance_pq.build(db, nsv=5, padded=20, out=tmp_path, train_n=2000)
    piv, cen, chunk, codes = load_pq(tmp_path)
    assert piv.shape == (256, 20) and cen.shape == (20,) and not cen.any()
    assert chunk.tolist() == [0, 4, 8, 12, 16, 20]
    assert codes.shape == (3000, 5) and info["chunks"] == 5
    recon = np.concatenate([piv[codes[:, j], chunk[j]:chunk[j + 1]] for j in range(5)], axis=1)
    assert ((db - recon) ** 2).mean() < 0.25 * db.var()


def test_core_runs_with_the_lance_pq_shell(tmp_path):
    pytest.importorskip("simulations.approximate_hits.cachecore")
    import fixture_v9 as fx

    D, _ = fx.world()
    dim = D["db"].shape[1]
    lance_pq.build(D["db"], nsv=max(1, dim // 4), padded=dim, out=tmp_path, train_n=2000)
    _, res = fx.run_sim("core_static", ["--core-shell-code", "pq", "--core-pq-dir", str(tmp_path), "--memory-accounting", "bytes",
                                        "--pool-dtype", "native", "--f", "0.99"])
    assert res["log"] and all(0.0 <= b["p"] <= 1.0 for b in res["log"])


def test_load_db_unpacks_the_simulator_loader(monkeypatch):
    from simulations.approximate_hits import online_sim

    monkeypatch.setattr(online_sim, "load", lambda prep, args: ({"db": "the database"}, "stream"))
    assert lance_pq.load_db("cell", "res") == "the database"
