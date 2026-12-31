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
