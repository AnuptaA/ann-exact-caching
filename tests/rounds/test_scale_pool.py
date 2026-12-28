import json
import os
from pathlib import Path

REPO = Path(__file__).parent.parent.parent
os.environ["RECAL_REPO"] = str(REPO)

import scale_baselines as sb  # noqa: E402
import scale_pool as sp  # noqa: E402
from simulations.approximate_hits import aker_bytes  # noqa: E402

STATUS = ("  Physical entries: 10\n  Virtual entries: 0\n"
          "  Vector pool: VectorSlotPool Status: {n} inserted out of total {n}, observed elements: 100\n")


def write(folder, series, x, ret, n):
    folder.mkdir(parents=True, exist_ok=True)
    out = f"{folder}/{series}_{x:g}.json"
    data = dict(args=dict(out=out, max_requests=None), summary=dict(hit_rate=0.4, retention_vs_backend=ret, queries=10),
                status=STATUS.format(n=n))
    Path(out).write_text(json.dumps(data))


def test_resize_converges(tmp_path, monkeypatch):
    out = tmp_path / "t"
    monkeypatch.setattr(sp.aker_tune, "OUT", out)
    monkeypatch.setattr(sp.aker_tune, "TARGET", 0.89)
    d, coord, budget = 10, 1, 0.01
    one = aker_bytes.bytes_of(aker_bytes.parse_status(STATUS.format(n=1000)), d, coord, 10, True)
    n_db = int(one / (budget * d * coord))
    monkeypatch.setattr(sb, "geometry", lambda prep: (n_db, d, coord))
    base = out / "cell" / "trace_b0.01"
    pre = out / "cell" / "trace_b0.01_pre"
    for series in ("prox", "init_at0.9"):
        for i in range(4):
            write(pre, series, 0.1 + i / 100, 0.95, 1050)
            if i < 3:
                write(base, series, 0.1 + i / 100, 0.95, 1050)
    (base / "POOL_FRAC").write_text("0.004")

    def fake_run(todo, workers, core):
        for prep, b, series, x in todo:
            pool = float(sp.aker_tune.POOL_FRAC)
            write(sp.aker_tune.cell_dir(prep, b), series, x, 0.95, int(1050 * pool / 0.004))

    monkeypatch.setattr(sp.aker_tune, "run_jobs", fake_run)
    res = sp.run_cell("cell", budget, 2, False)
    assert res["accepted"]
    assert res["history"][0]["pool_scale"] < 1
    assert len(res["history"]) == 1
    assert (base / "RESIZE.json").exists()
    assert (out / "cell" / "trace_b0.01_pool1").exists()
