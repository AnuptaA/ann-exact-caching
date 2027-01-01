import importlib.util
from pathlib import Path

ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


def test_tq_share_round_steps():
    name = "u252-v14-timed-triviaqa2-b4"
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROUNDS / name / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    steps = mod.post("triviaqa", mod.CELL, mod.TUNE, 8)
    names = [s[0] for s in steps]
    assert names[1] == "triviaqa-ip-0.99_base_ref_start" and names[-2] == "triviaqa-ip-0.99_base_ref_end"
    assert names[3:5] == ["triviaqa-ip-0.99_b0.01_phi0.25_node", "triviaqa-ip-0.99_b0.01_phi0.75_node"]
    ours = [s for s in steps if s[0].endswith("_ours")]
    assert [s[0] for s in ours] == ["triviaqa-ip-0.99_b0.01_phi0.25_ours", "triviaqa-ip-0.99_b0.01_phi0.75_ours"]
    for (phi, budget), step in zip(mod.BUDGETS.items(), ours):
        assert f"--budget {budget}" in step[1] and f"u252-v14-timed-triviaqa2-b4/triviaqa/triviaqa-ip-0.99_b0.01_phi{phi:g}_node/backend_deep_lat.npy" in step[1]
