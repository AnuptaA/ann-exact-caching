import importlib.util
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


def test_drift3_groups(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 512)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    spec = importlib.util.spec_from_file_location("u144_t", ROUNDS / "u144-recal-state-spacev-drift3" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        names = set()
        for cell, budget in mod.cells("spacev"):
            names |= {n for n, _ in mod.jobs("spacev", cell, budget, 8)}
            names |= {s[0] for s in mod.post("spacev", cell, budget, 8) if "timing" in s[1] or True}
    except SystemExit as exc:
        pytest.skip(f"source inputs missing locally: {exc}")
    for group in ("shift_debt", "shift_none", "shift_hold", "unservable_ours"):
        assert all(f"spacev-aker-0.6_{group}_s{i}" in names for i in range(3))
