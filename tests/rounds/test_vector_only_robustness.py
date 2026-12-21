import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ["RECAL_REPO"] = str(ROOT)
sys.path.insert(0, str(ROOT / "scripts" / "rounds"))
sys.path.insert(0, str(ROOT / "simulations" / "approximate_hits"))

import baseline_settings as bs  # noqa: E402
import qv_det_final as fin  # noqa: E402


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), ROOT / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vector_only_sizes_are_the_budget_in_native_vectors():
    n, d = 10_000_000, 100
    assert bs.aker_pool_slots_vec(0.01, n, d, 1) == 100_000
    assert bs.qv_points_vec(0.01, n, d, 1) == 100_000
    assert bs.qv_points_vec(0.001, 23_900_000, 768, 4) % bs.QV_N_MINI == 0
    assert bs.aker_pool_slots_vec(0.01, n, d, 1) > bs.aker_pool_slots_old(0.01, n, d, 1, 10)


def test_vector_only_steps_on_the_decision_cells_only():
    for rnd in ("p03-aker", "p04-qvcache"):
        mod = load(rnd)
        for cell, budget in sorted(bs.DECISION) + [("spacev-aker-0.6", 0.1)]:
            names = [s[0] for s in mod.post("x", cell, budget, 1)]
            assert any(n.endswith("vectoronly") or n.endswith("vecbudget") for n in names) == ((cell, budget) in bs.DECISION)
            exp = mod.expected("x", cell, budget)
            assert any("vector_only.json" in e or "vectoronly" in e for e in exp) == ((cell, budget) in bs.DECISION)


def test_max_regions_is_passed_on_and_caps_the_charged_regions(tmp_path, monkeypatch):
    extra = fin.extra_of(dict(D=0.1, mini=2, p=0.9, pca_dim=16, buckets=8, capacity=1000, regions_charged=50, max_regions=5000))
    assert extra[extra.index("--max-regions") + 1] == "5000"
    assert "--max-regions" not in fin.extra_of(dict(D=0.1, mini=2, p=0.9, pca_dim=16, buckets=8))
    cell = dict(budget_bytes=30_000_000, native_coord_bytes=1, dim=100)
    monkeypatch.setattr(fin, "load", lambda path: cell)
    uncapped = fin.sized_args("w", "0.01", dict(pca_dim=16), 60_000)
    capped = fin.sized_args("w", "0.01", dict(pca_dim=16, max_regions=5000), 60_000)
    assert capped["regions_charged"] == 5000 and capped["capacity"] > uncapped["capacity"]
