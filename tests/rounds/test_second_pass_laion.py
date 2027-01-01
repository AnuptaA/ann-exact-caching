import importlib.util
from pathlib import Path

ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


def test_second_pass_changes_only_budget():
    name = "u254-v14-untimed-laion-second-pass"
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROUNDS / name / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    jobs = dict(mod.jobs("laion", "rerun-v14", 0.0, 8))
    sets = jobs["rc-diffusiondb_centers_double_s0"]
    assert "budget=0.009800941" in sets and "seed=0" in sets
    assert any(s.startswith("out=") and s.endswith("rc-diffusiondb_centers_double_s0") for s in sets)
    old = mod.rv.SPEC["rc-diffusiondb_centers_double_s0|pb4-v6-sensitivity"]["sets"]
    assert [s for s in old if "@B@" not in s and not s.startswith("out=")] == [s for s in sets if not s.startswith(("budget=", "out="))]
