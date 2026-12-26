"""One untimed Aker or Proximity+ run of pbc4-aker-bytecheck at the tuned setting, then its byte check.
Refuses to start unless the preflight passed. lib.json records the shim directory and the filter environment."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("aker", "prox"))
    ap.add_argument("--cell", required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--T", type=float, default=bs.T0)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--stream", default="trace")
    ap.add_argument("--vec", action="store_true")
    ap.add_argument("--preflight", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pre = Path(a.preflight) / "preflight.json"
    if not pre.exists():
        raise SystemExit(f"{pre} missing: the library check did not pass")
    mode_check = json.loads(pre.read_text())["modes"][a.mode]
    if not mode_check["ok"]:
        raise SystemExit(f"library check of {a.mode} mode failed: {mode_check.get('why')}")
    shim_dir = mode_check["shim_dir"]
    out = Path(a.out)
    rc = bs.timed_aker(a.mode, a.cell, a.budget, a.T, a.k, out, a.stream, vector_only=a.vec, timed=False, shim_dir=shim_dir)
    if rc != 0:
        return rc
    tuned = json.loads((bs.common.REPO / bs.tuned_path("aker", a.cell, a.budget, a.T, a.k)).read_text())[a.mode]
    (out / "lib.json").write_text(json.dumps(dict(shim_dir=shim_dir, series=tuned["series"], preflight=str(pre)), indent=1))
    bs.write_bytes_check(a.cell, a.budget, a.k, a.mode, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
