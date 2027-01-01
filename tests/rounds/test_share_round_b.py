import importlib.util
from pathlib import Path

ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


def test_rule_b_share_round_steps():
    name = "u251m-v14-timed-medrag-ruleb-shares"
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROUNDS / name / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    steps = mod.post("medrag", mod.CELL, mod.TUNE, 8)
    names = [s[0] for s in steps]
    assert names[1] == "medrag-ip-100k_base_ref_start" and names[-2] == "medrag-ip-100k_base_ref_end"
    ours = [s for s in steps if s[0].endswith("_ours")]
    assert len(ours) == 3
    for (phi, budget), step in zip(mod.BUDGETS.items(), ours):
        assert f"--budget {budget}" in step[1] and f"_phi{phi:g}_ours" in step[0]
