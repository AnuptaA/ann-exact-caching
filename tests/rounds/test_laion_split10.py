import importlib.util
from pathlib import Path

ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


def test_laion_split10_steps():
    name = "u253-v14-timed-laion-split10"
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROUNDS / name / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    steps = mod.post("laion", mod.CELL, 0.1, 8)
    names = [s[0] for s in steps]
    assert names[:2] == ["rc-diffusiondb_nodes_check", "rc-diffusiondb_anchor_start"]
    assert names[-2:] == ["rc-diffusiondb_anchor_end", "rc-diffusiondb_anchor_report_end"]
    ours = [s for s in steps if s[0].endswith("_ours")]
    assert [s[0] for s in ours] == [f"rc-diffusiondb_b0.1_phi{p}_ours" for p in ("0.25", "0.5", "0.75")]
    budgets = ["0.024819730", "0.049780628", "0.074785021"]
    for budget, step in zip(budgets, ours):
        assert f"--budget {budget}" in step[1] and "--seed 0" in step[1]
