#!/usr/bin/env python3
"""Copies the selected Aker and Proximity+ runs of one cell (tuning folder, full stream and stage-1 prefix) and the request-stream
statistics of its prep to one folder (read-only on the tuning results).

  python simulations/approximate_hits/aker_real/collect_tuned.py TUNED_JSON TUNE_DIR OUT_DIR
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "simulations/approximate_hits/results/online"
WINDOW = 5000


def stream_stats(cell, warmup):
    stream = np.load(RES / cell / "streams.npz")["trace"]
    seen = np.zeros(int(stream.max()) + 1, bool)
    repeat = np.empty(len(stream), bool)
    for i, qi in enumerate(stream):
        repeat[i] = seen[qi]
        seen[qi] = True
    measured = repeat[warmup:]
    return {"requests": int(len(stream)), "distinct_queries": int(seen.sum()), "warmup": warmup,
            "measured": int(len(measured)), "repeat_share_measured": float(measured.mean()),
            "repeat_requests_measured": int(measured.sum()),
            "distinct_in_measured": int(len(np.unique(stream[warmup:]))),
            "window": WINDOW,
            "repeat_per_window": [int(measured[i:i + WINDOW].sum()) for i in range(0, len(measured), WINDOW)],
            "n_queries_file": int(len(np.load(RES / cell / "q.npy", mmap_mode="r")))}


def main():
    tuned_path, tune_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    tuned = json.loads(tuned_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(tuned_path, out / "selected.json")
    base = tune_dir / tuned["cell"]
    for mode in ("aker", "prox"):
        sel = tuned[mode]
        name = f"{sel['series']}_{sel['x']:g}.json"
        for tag, folder in (("full", f"trace_b{tuned['budget']:g}"), ("prefix", f"trace_b{tuned['budget']:g}_pre")):
            src = base / folder / name
            if src.exists():
                shutil.copy(src, out / f"{mode}_{tag}.json")
            else:
                print(f"missing {src}")
    warmup = json.loads((out / "aker_full.json").read_text())["args"]["warmup"]
    stats = stream_stats(tuned["cell"], int(warmup or 0))
    (out / "stream_stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
