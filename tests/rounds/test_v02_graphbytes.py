import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rounds"))


def _load():
    spec = importlib.util.spec_from_file_location("v02_jobs", ROOT / "scripts/rounds/v02-graphbytes/jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_only_spacev_seed_zero_jobs_write_to_the_round_folder(monkeypatch):
    import common
    monkeypatch.setattr(common, "base_sets", lambda cell, budget, out, *a, **k: [f"out={out}"])
    jobs_mod = _load()
    assert jobs_mod.cells("laion") == []
    cells = jobs_mod.cells("spacev")
    assert len(cells) == 2
    for cell, budget in cells:
        built = jobs_mod.jobs("spacev", cell, budget, 8)
        for name, sets in built:
            assert name.endswith("_s0")
            assert any("v02-graphbytes" in s for s in sets)
            assert not any("r09-diskannpq" in s for s in sets)
