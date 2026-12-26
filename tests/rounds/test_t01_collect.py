import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "scripts" / "rounds"
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("collect", ROOT / "t01-list-baseline-runs" / "collect.py")
collect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collect)


def make(res):
    base = res / "baselines" / "aker_tune_diskann" / "cell" / "trace_b0.01"
    base.mkdir(parents=True)
    (base / "prox_0.1.json").write_text('{"hit": 1}')
    (base / "prox_0.2.json").write_text('{"note": "TripClick"}')
    (base / "prox_0.3.json").write_text('{"key": "password=abcdefgh12345"}')
    (base / "arr.npy").write_bytes(b"0" * 10)
    dry = res / "baselines" / "aker_tune_diskann_dry" / "c"
    dry.mkdir(parents=True)
    (dry / "a.json").write_text("{}")
    qv = res / "qvcache_det_diskann" / "cell" / "b0.01" / "runs"
    qv.mkdir(parents=True)
    (qv / "full_x.json").write_text("{}")
    (qv / "timed_x.json").write_text("{}")
    (qv / "x.perq.npz").write_bytes(b"0")


def test_plan_keeps_results_and_flags_the_rest(monkeypatch, tmp_path):
    make(tmp_path)
    monkeypatch.setattr(collect, "RES", tmp_path)
    keep, skipped, by_reason = collect.plan()
    names = sorted(p.name for p, _ in keep)
    assert names == ["full_x.json", "prox_0.1.json"]
    assert {r for _, _, r in skipped} == {"path", "tripclick", "secret_assignment"}
    assert by_reason["type"]["files"] == 2 and by_reason["timed_file"]["files"] == 1
    assert collect.tuning_structure(keep) == {"aker_tune_diskann/cell/trace_b0.01": {"runs": 1}}
