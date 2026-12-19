import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "scripts" / "rounds"


def load():
    spec = importlib.util.spec_from_file_location("r15", ROOT / "r15-lancebg" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_only_triviaqa_runs_the_check():
    mod = load()
    assert mod.cells("spacev") == [] and mod.cells("triviaqa") == [("triviaqa-ip-0.6", 0.01)]
    (name, cmd, marker, keep), = mod.post("triviaqa", "triviaqa-ip-0.6", 0.01, 8)
    assert name == "lance_bg_check" and "lance_bg_check.py" in cmd and "--miss-share 0.704" in cmd
    assert marker.endswith("lance_bg_check.json") and "LANCE_INSTANCE_ROLE=1" in cmd
