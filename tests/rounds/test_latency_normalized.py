import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "rounds"))

import latency_normalized as ln  # noqa: E402


def test_factor_scales_only_the_cache_path():
    dt = [1.0, 1.0, 2.0, 2.0]
    lat = [1.0, 1.0, 12.0, 12.0]
    rec = {"timing": {"lat_ms": lat, "dt_ms": dt, "hit_rate_timed": 0.5}}
    out = ln.normalized(rec, 10.0, 1.1)
    assert np.isclose(out["normalized"]["mean_ms"], np.mean(lat) + 0.1 * np.mean(dt))
    assert np.isclose(out["raw_speedup"], 10.0 / np.mean(lat))
    assert ln.normalized(rec, 10.0, 1.0)["normalized"] == out["raw"]


def test_factor_applied_only_when_both_checks_agree_and_miss_the_same_way(tmp_path):
    import json

    import cachepath_factor as cf

    def speed(new, stored=1.0):
        return {"dt_ms_mean_stored": stored, "dt_ms_mean_new": new, "ratio": new / stored, "ok": abs(new / stored - 1) <= 0.03}

    def run(a, b):
        files = []
        for i, x in enumerate((a, b)):
            f = tmp_path / f"s{i}.json"
            f.write_text(json.dumps(speed(x)))
            files.append(f)
        out = tmp_path / "f.json"
        cf.main("m", files[0], files[1], out)
        return json.loads(out.read_text())

    assert run(0.90, 0.91)["applied"]
    assert not run(0.98, 0.945)["applied"]
    assert not run(0.90, 1.10)["applied"]
    assert not run(0.99, 1.00)["applied"]
