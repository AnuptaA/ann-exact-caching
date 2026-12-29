import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
import state_rerun as sr

ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


class FakeSource:
    def __init__(self, names, budget):
        self.names, self.budget = names, budget

    def cells(self, dataset):
        return [("cell", self.budget)]

    def jobs(self, dataset, cell, budget, threads):
        return [(n, [f"prep=x", f"budget={budget}", f"out={common.RUNS / 'src' / dataset / n}", "seed=0", "core_ef1=32"])
                for n in self.names]


def load_round(monkeypatch, rnd, source):
    monkeypatch.setattr(sr, "load_source", lambda name: source)
    monkeypatch.setattr(common, "DRY", False)
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), ROUNDS / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_medrag_t_round_changes_only_budget_seed_and_out(monkeypatch):
    src = FakeSource(["medrag-ip-100k_T0.8_s0", "medrag-ip-100k_T0.95_s0"], 0.001)
    mod = load_round(monkeypatch, "u102-recal-state-medrag-t", src)
    jobs = mod.jobs("medrag", "cell", 0.001, 5)
    assert [n for n, _ in jobs] == [f"medrag-ip-100k_T0.95_s{s}" for s in (0, 1, 2)]
    for n, sets in jobs:
        d = dict(s.split("=", 1) for s in sets)
        assert float(d["budget"]) == pytest.approx(0.001 - 4_190_000 * 1.10 / (23_888_832 * 3076))
        assert d["out"].endswith(f"u102-recal-state-medrag-t/medrag/{n}")
        assert d["seed"] == n[-1] and d["core_ef1"] == "32"
    assert mod.expected("medrag", "cell", 0.001)[-1] == "cell_b0.001_report/report.json"
