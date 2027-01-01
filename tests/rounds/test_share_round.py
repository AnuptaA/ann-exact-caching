import importlib.util
from pathlib import Path

ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


def load():
    name = "u250m-v14-timed-medrag-shares"
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROUNDS / name / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_share_round_step_order_and_budget():
    mod = load()
    names = [s[0] for s in mod.post("medrag", mod.CELL, mod.TUNE, 8)]
    assert names == [
        "medrag-ip-100k_nodes_check", "medrag-ip-100k_base_ref_start", "medrag-ip-100k_reference_start",
        "medrag-ip-100k_b0.001_phi0.75_ours", "medrag-ip-100k_b0.001_phi0.25_node", "medrag-ip-100k_b0.001_phi0.5_node",
        "medrag-ip-100k_b0.001_phi0.75_node", "medrag-ip-100k_base_ref_end", "medrag-ip-100k_reference_end"]
    ours = mod.post("medrag", mod.CELL, mod.TUNE, 8)[3][1]
    assert "--budget 0.000711047" in ours and "--seed 0" in ours
    assert mod.cells("laion") == []
