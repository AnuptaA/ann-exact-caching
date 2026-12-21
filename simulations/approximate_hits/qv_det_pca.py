#!/usr/bin/env python3
"""PCA sampling check of the tuned QVCache: the cell's final setting on the full stream with other PCA sample rates
(QV_PCA_SAMPLE_RATE: 1 in N of the 100K-vector sample file; the tuning uses 10). Reports hit rate and retention per rate.

  QV_DIR=... QV_RES=... python3 simulations/approximate_hits/qv_det_pca.py CELL:BUDGET ... [--rates 100 1]
"""
import os
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from qv_det_final import extra_of, load      # noqa: E402
from qv_sweep import RES, _run               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--rates", type=int, nargs="+", default=[100, 1])
    a = ap.parse_args()
    for c in a.cells:
        w, b = c.split(":")
        cell = RES / w / f"b{b}"
        fin = load(cell / "final.json")
        base = load(cell / "runs" / f"full_{fin['setting']}.json")
        out = {"setting": fin["setting"], "rates": {"10": dict(hit_rate=base["hit_rate"], retention=base["retention"])}}
        for rate in a.rates:
            os.environ["QV_PCA_SAMPLE_RATE"] = str(rate)
            name = f"pca{rate}_{fin['setting']}"
            _run(w, b, name, extra_of(base["args"]))
            f = cell / "runs" / f"{name}.json"
            if not f.exists():
                sys.exit(f"no result for PCA sample rate {rate}")
            r = load(f)
            out["rates"][str(rate)] = dict(hit_rate=r["hit_rate"], retention=r["retention"])
        (cell / "pca_check.json").write_text(json.dumps(out, indent=1))
        print(w, b, json.dumps(out["rates"]), flush=True)


if __name__ == "__main__":
    main()
