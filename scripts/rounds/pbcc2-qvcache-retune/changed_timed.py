"""Timed rerun of a QVCache cell's final setting, only when the new result differs from the old one.

Differs: another setting, hit rate or retention (the cell has no old result: it counts as changed). The timed run is
qv_det_final.py --timed, which needs QV_* environment variables of the caller."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

FIELDS = ("setting", "hit_mean", "retention_mean")


def changed(old: dict | None, new: dict) -> bool:
    return old is None or any(old.get(k) != new.get(k) for k in FIELDS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--tol", required=True)
    ap.add_argument("--out-suffix", default="")
    ap.add_argument("--require-meets", action="store_true", help="no timed run for a result that does not meet the floor")
    a = ap.parse_args()
    old = json.loads(Path(a.old).read_text()) if Path(a.old).exists() else None
    new = json.loads(Path(a.new).read_text())
    if a.require_meets and not new.get("meets_target_fresh"):
        (Path(a.dir) / f"timed_decision{a.out_suffix}.json").write_text(json.dumps(dict(changed=False, reason="no setting meets the floor"), indent=1))
        print(f"{a.cell}: no setting meets the floor; no timed rerun")
        return 0
    note = Path(a.dir) / f"timed_decision{a.out_suffix}.json"
    if not changed(old, new):
        note.write_text(json.dumps(dict(changed=False, setting=new["setting"]), indent=1))
        print(f"{a.cell}: result unchanged ({new['setting']}); no timed rerun")
        return 0
    note.write_text(json.dumps(dict(changed=True, old=old and {k: old.get(k) for k in FIELDS}, new={k: new.get(k) for k in FIELDS}), indent=1))
    cmd = [sys.executable, a.final, a.cell, "--workers", "1", "--timed", "--prefix", a.prefix, "--tol", a.tol]
    if a.out_suffix:
        cmd += ["--out-suffix", a.out_suffix]
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
