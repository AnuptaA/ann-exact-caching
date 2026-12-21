import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ["RECAL_REPO"] = str(ROOT)
sys.path.insert(0, str(ROOT / "scripts" / "rounds"))
sys.path.insert(0, str(ROOT / "simulations" / "approximate_hits"))


def load_jobs():
    spec = importlib.util.spec_from_file_location("e00_jobs", ROOT / "scripts" / "rounds" / "p02b-qvregions" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_round_builds_qvcache_itself_and_runs_only_on_spacev():
    d = ROOT / "scripts" / "rounds" / "p02b-qvregions"
    assert (d / "BRANCH").read_text().strip() == "recal"
    assert "run.py p02b-qvregions spacev" in (d / "spacev.sh").read_text()
    assert "p02b-qvregions" < "p03-aker" < "p04-qvcache"
    mod = load_jobs()
    assert mod.cells("spacev") and not mod.cells("laion")
    names = [s[0] for s in mod.post("spacev", *mod.cells("spacev")[0], 8)]
    assert names == ["build_qvcache", "spacev-aker-0.6_e00cell", "spacev-aker-0.6_e00probe"]


def test_probe_sizes_each_configuration_at_its_own_count(tmp_path, monkeypatch):
    import qv_bytes
    import qv_regions_probe as probe

    cell_dir = tmp_path / "w" / "b0.01"
    (cell_dir / "runs").mkdir(parents=True)
    cell = dict(budget_bytes=50_000_000, native_coord_bytes=1, dim=100, budget_frac=0.01, n_db=10_000_000, budget=3000)
    (cell_dir / "cell.json").write_text(json.dumps(cell))
    monkeypatch.setattr(probe, "RES", tmp_path)
    monkeypatch.setattr(sys, "argv", ["probe", "w:0.01", "--workers", "1"])
    counts = {16: 28000, 32: 40000}

    def fake_run(w, b, name, extra):
        dims = int(extra[extra.index("--pca-dim") + 1])
        cap = int(extra[extra.index("--max-regions") + 1]) if "--max-regions" in extra else 0
        D = float(extra[extra.index("--D") + 1])
        out = dict(hit_rate=0.1 + D / 10, retention=0.95 - D, pca_regions={"end": min(counts[dims], cap or 10 ** 9)})
        (cell_dir / "runs" / f"{name}.json").write_text(json.dumps(out))

    monkeypatch.setattr(probe, "_run", fake_run)
    probe.main()
    res = json.loads((cell_dir / "regions_probe.json").read_text())
    assert res["regions_per_grid"] == {"16x8": 28000, "32x16": 40000}
    by = {(t["dims"], t["cap"], t.get("rule")): t for t in res["table"]}
    assert by[(16, 5000, None)]["regions"] == 5000
    assert by[(16, 5000, None)]["capacity"] > by[(16, 0, None)]["capacity"]
    assert by[(16, 0, "vector-only")]["capacity"] == 100000
    assert by[(16, 0, None)]["capacity"] == qv_bytes.capacity(50_000_000, 100, 1, 16, 28000)
    assert (cell_dir / "regions_probe.md").exists()
