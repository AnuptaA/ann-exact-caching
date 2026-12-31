"""Raw and cache-path-normalized latency of a timed ReCal recording, side by side.

  latency_normalized.py <ogreedy.json> <alone_ms> <factor.json>

The factor multiplies only the fresh cache-path time (timing.dt_ms); the composed backend part of a miss (lat_ms - dt_ms) and the
DiskANN-alone mean (alone_ms) are not scaled. Without an applying factor the normalized values equal the raw ones."""
import json
import sys
from pathlib import Path

import numpy as np


def summarize(lat: np.ndarray) -> dict:
    return {"mean_ms": float(lat.mean()), "p50_ms": float(np.percentile(lat, 50)), "p99_ms": float(np.percentile(lat, 99))}


def normalized(recording: dict, alone_ms: float, factor: float) -> dict:
    timing = recording["timing"]
    lat, dt = np.asarray(timing["lat_ms"], float), np.asarray(timing["dt_ms"], float)
    norm = lat + (factor - 1.0) * dt
    raw_s, norm_s = summarize(lat), summarize(norm)
    return {"factor": factor, "alone_ms": alone_ms, "raw": raw_s, "normalized": norm_s,
            "raw_speedup": alone_ms / raw_s["mean_ms"], "normalized_speedup": alone_ms / norm_s["mean_ms"],
            "hit_rate_timed": timing["hit_rate_timed"]}


def main(recording: Path, alone_ms: float, factor_file: Path) -> int:
    spec = json.loads(factor_file.read_text())
    factor = spec["factor"] if spec["applies"] else 1.0
    result = normalized(json.loads(recording.read_text()), alone_ms, factor)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])))
