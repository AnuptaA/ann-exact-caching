"""Compare a rerun of a timed ReCal run with the stored recording: mean timing.dt_ms within 3%, timing.hit and
timing.hit_rate_timed identical (and the served and audit positions, which the stored run logged).

  python speed_compare.py --stored-s3 KEY --new FILE --out speed.json        (KEY is under s3://$RECAL_BUCKET/)
Exits 1 when a check fails."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

TOL = 0.03


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stored-s3", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--soft", action="store_true", help="a dt_ms miss alone does not fail the step")
    a = ap.parse_args()
    tmp = Path(a.out).parent / "stored_ogreedy.json"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["aws", "s3", "cp", "--only-show-errors", f"s3://{os.environ['RECAL_BUCKET']}/{a.stored_s3}", str(tmp)], check=True)
    old, new = (json.loads(Path(p).read_text()) for p in (tmp, a.new))
    ot, nt = old["timing"], new["timing"]
    mean_old = sum(ot["dt_ms"]) / len(ot["dt_ms"])
    mean_new = sum(nt["dt_ms"]) / len(nt["dt_ms"])
    result = {"dt_ms_mean_stored": mean_old, "dt_ms_mean_new": mean_new, "ratio": mean_new / mean_old,
              "dt_ms_within_3pct": abs(mean_new / mean_old - 1) <= TOL,
              "hit_identical": ot["hit"] == nt["hit"], "hit_rate_timed_identical": ot["hit_rate_timed"] == nt["hit_rate_timed"],
              "served_pos_identical": old.get("served_pos") == new.get("served_pos"),
              "audit_pos_identical": old.get("audit_pos") == new.get("audit_pos"), "n_timed": [len(ot["hit"]), len(nt["hit"])]}
    result["ok"] = all(result[k] for k in ("dt_ms_within_3pct", "hit_identical", "hit_rate_timed_identical"))
    Path(a.out).write_text(json.dumps(result, indent=1))
    print("SPEED:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in result.items()})
    behavior_ok = result["hit_identical"] and result["hit_rate_timed_identical"]
    return 0 if (behavior_ok if a.soft else result["ok"]) else 1


if __name__ == "__main__":
    sys.exit(main())
