import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
import state_rerun as sr

ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


class FakeSource:
    def __init__(self, names, budget, cell="cell"):
        self.names, self.budget, self.cell = names, budget, cell

    def cells(self, dataset):
        return [(self.cell, self.budget)]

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


class FakeDrift:
    def __init__(self, jobs_, post_):
        self._jobs, self._post = jobs_, post_

    def cells(self, dataset):
        return [("medrag-ip-100k", 0.001)]

    def jobs(self, dataset, cell, budget, threads):
        return self._jobs

    def post(self, dataset, cell, budget, threads):
        return self._post


def test_medrag_drift_round_rewrites_jobs_and_post_steps(monkeypatch):
    out = lambda n: f"--out {common.RUNS / 'src' / 'medrag' / n}"
    oracle = ("medrag-ip-100k_oracleA_s0", ["budget=0.001", "seed=0", f"out={common.RUNS / 'src' / 'medrag' / 'o'}"])
    step = lambda n: (n, f"python x --budget 0.001 --seed 0 {out(n)}", str(common.RUNS / "src" / "medrag" / n / "ogreedy.json"), [])
    first = FakeDrift([oracle], [step("medrag-ip-100k_drift_debt_s0")])
    second = FakeDrift([], [("medrag-ip-100k_prep", "prep", "marker", []), step("medrag-ip-100k_multishift_none_s0"),
                            step("medrag-ip-100k_multishift_hold_s0"),
                            ("medrag-ip-100k_unservable_report", "rep", "r.json", [])])
    sources = {"p9zzm6-drift-v13": first, "p9zzm7-drift-extra-v13": second}
    monkeypatch.setattr(sr, "load_source", lambda name: sources[name])
    monkeypatch.setattr(common, "DRY", False)
    spec = importlib.util.spec_from_file_location("u103", ROUNDS / "u103-recal-state-medrag-drift" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    jobs = mod.jobs("medrag", "medrag-ip-100k", 0.001, 5)
    assert [n for n, _ in jobs] == [f"medrag-ip-100k_oracleA_s{s}" for s in (0, 1, 2)]
    steps = mod.post("medrag", "medrag-ip-100k", 0.001, 5)
    names = [s[0] for s in steps]
    assert names[:3] == [f"medrag-ip-100k_drift_debt_s{s}" for s in (0, 1, 2)]
    assert "medrag-ip-100k_prep" in names and not any("multishift_none" in n or "unservable_report" in n for n in names)
    assert names[-1] == "medrag-ip-100k_b0.001_report"
    hold = [s for s in steps if s[0] == "medrag-ip-100k_multishift_hold_s2"][0]
    reduced = 0.001 - 3_664_000 * 1.10 / (23_888_832 * 3076)
    assert f"--budget {reduced:.9f}" in hold[1] and "--seed 2" in hold[1]
    assert hold[2].endswith("u103-recal-state-medrag-drift/medrag/medrag-ip-100k_multishift_hold_s2/ogreedy.json")
    assert "u103-recal-state-medrag-drift/medrag/medrag-ip-100k_multishift_hold_s2 " in hold[1] + " "


def test_spacev_tk_round_groups_and_budgets(monkeypatch):
    names = [f"spacev-aker-0.99_{a}_s0" for a in ("T0.8", "T0.85", "T0.95", "k1", "k5", "k100")]
    src = FakeSource(names, 0.01, "spacev-aker-0.99")
    monkeypatch.setattr(sr, "load_source", lambda name: src)
    monkeypatch.setattr(common, "DRY", False)
    spec = importlib.util.spec_from_file_location("u107", ROUNDS / "u107-recal-state-spacev-tk" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    jobs = mod.jobs("spacev", "spacev-aker-0.99", 0.01, 4)
    assert len(jobs) == 15 and not any("k100" in n for n, _ in jobs)
    k1 = dict(s.split("=", 1) for s in dict(jobs)["spacev-aker-0.99_k1_s1"])
    assert float(k1["budget"]) == pytest.approx(0.01 - 685_652 * 1.05 / 1e9)


def test_spacev_updates_round_has_six_groups_three_seeds(monkeypatch):
    names = [f"spacev-aker-0.6_upd_{s}_{v}_s{k}" for s in ("burst", "gradual") for v in ("debt", "none", "frozen") for k in (0, 1)]
    src = FakeSource(names, 0.01, "spacev-aker-0.6")
    monkeypatch.setattr(sr, "load_source", lambda name: src)
    monkeypatch.setattr(common, "DRY", False)
    spec = importlib.util.spec_from_file_location("u120", ROUNDS / "u120-recal-state-spacev-updates" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert len(mod.jobs("spacev", "spacev-aker-0.6", 0.01, 2)) == 18


def test_medrag_drift2_round_has_oracle_groups_only(monkeypatch):
    names = [f"medrag-ip-100k_{a}_s0" for a in ("oracleA", "oracleB", "drift_debt")]
    src = FakeSource(names, 0.001, "medrag-ip-100k")
    src.post = lambda *a: []
    monkeypatch.setattr(sr, "load_source", lambda name: src)
    monkeypatch.setattr(common, "DRY", False)
    spec = importlib.util.spec_from_file_location("u123", ROUNDS / "u123-recal-state-medrag-drift2" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    jobs = mod.jobs("medrag", "medrag-ip-100k", 0.001, 2)
    assert len(jobs) == 6 and all("drift" not in n for n, _ in jobs)
    d = dict(s.split("=", 1) for s in dict(jobs)["medrag-ip-100k_oracleA_s0"])
    assert float(d["budget"]) == pytest.approx(71_481_236 / (23_888_832 * 3076), rel=1e-6)
