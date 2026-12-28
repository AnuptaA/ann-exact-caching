import json
import os
from pathlib import Path

REPO = Path(__file__).parent.parent.parent
os.environ["RECAL_REPO"] = str(REPO)

import scale_baselines as sb  # noqa: E402
from simulations.approximate_hits import aker_bytes  # noqa: E402

STATUS = ("  Total entries: 10\n  Physical entries: 10\n  Virtual entries: 0\n"
          "  Vector pool: VectorSlotPool Status: 100 inserted out of total 100, observed elements: 100\n")


def write(folder, series, x, hit, ret, max_requests=None, status=STATUS):
    folder.mkdir(parents=True, exist_ok=True)
    out = f"{folder}/{series}_{x:g}.json"
    data = dict(args=dict(out=out, max_requests=max_requests),
                summary=dict(hit_rate=hit, retention_vs_backend=ret, queries=1000), status=status)
    Path(out).write_text(json.dumps(data))


def setup(tmp_path, monkeypatch):
    out = tmp_path / "aker_tune"
    monkeypatch.setattr(sb.aker_tune, "OUT", out)
    monkeypatch.setattr(sb.aker_tune, "TARGET", 0.89)
    pre = out / "cell" / "trace_b0.01_pre"
    full = out / "cell" / "trace_b0.01"
    for i in range(6):
        write(pre, "prox", 0.1 + i / 100, 0.5 - i / 100, 0.95)
    (full / "..").resolve().mkdir(exist_ok=True)
    (full / "POOL_FRAC").parent.mkdir(parents=True, exist_ok=True)
    (full / "POOL_FRAC").write_text("0.004")
    return pre, full


def test_move_stale(tmp_path):
    write(tmp_path, "prox", 0.1, 0.1, 0.9)
    write(tmp_path, "prox", 0.2, 0.1, 0.9, max_requests=40000)
    assert sb.move_stale(tmp_path) == ["prox_0.2.json"]
    assert (tmp_path / sb.STALE_DIR / "prox_0.2.json").exists()
    assert (tmp_path / "prox_0.1.json").exists()


def test_batches_stop_at_pass(tmp_path, monkeypatch):
    pre, full = setup(tmp_path, monkeypatch)
    d, coord = 10, 1
    per_obj = aker_bytes.bytes_of(aker_bytes.parse_status(STATUS), d, coord, 10, False)
    budget = 0.01
    n_db = int(per_obj / (budget * d * coord))
    ran = []

    def fake_run(todo, workers, core):
        for prep, b, series, x in todo:
            ran.append(x)
            over = len(ran) <= 3
            write(full, series, x, 0.4, 0.95, status=STATUS if not over else STATUS.replace("100 inserted", "900 inserted"))

    monkeypatch.setattr(sb.aker_tune, "run_jobs", fake_run)
    ranked, tried, new = sb.confirm_mode("cell", budget, "prox", 2, 10, (n_db, d, coord))
    assert len(ranked) == 6
    assert new == 5
    assert not any(r["passes"] for r in list(tried.values())[:3])
    assert any(r["passes"] for r in tried.values())


def test_run_cell_writes_summary(tmp_path, monkeypatch):
    pre, full = setup(tmp_path, monkeypatch)
    d, coord = 10, 1
    per_obj = aker_bytes.bytes_of(aker_bytes.parse_status(STATUS), d, coord, 10, False)
    n_db = int(per_obj / (0.01 * d * coord))
    monkeypatch.setattr(sb, "geometry", lambda prep: (n_db, d, coord))

    def fake_run(todo, workers, core):
        for prep, b, series, x in todo:
            write(full, series, x, 0.4, 0.95)

    monkeypatch.setattr(sb.aker_tune, "run_jobs", fake_run)
    out = sb.run_cell("cell", 0.01, 2)
    assert out["prox"]["passed"] and out["aker"]["ranked"] == 0
    assert (full / "BASELINES.json").exists()
