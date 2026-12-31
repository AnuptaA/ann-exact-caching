"""Compare a rerun's ogreedy.json with the stored one, leaf by leaf, leaving out wall-clock fields, the output path and the commit.

  python identity_compare.py --stored-s3 KEY --new FILE --out identity.json     (KEY is under s3://$RECAL_BUCKET/)
Exits 1 when any other leaf differs."""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

TIME_KEYS = {"ex_wall_s", "calib_s", "calib_cpu_s", "diag_s", "diag_cpu_s", "repop_s", "repop_cpu_s", "maintenance_cpu"}
EVENT_TIME = {("ef2_auto", "s")}


def skip(path: str, parent_event: str | None) -> bool:
    key = path.rsplit("/", 1)[-1]
    return (key in TIME_KEYS or path in ("/args/out", "/git_commit") or path.startswith("/maintenance_cpu")
            or (parent_event, key) in EVENT_TIME)


def walk(a, b, path, diffs, event=None):
    if type(a) != type(b):
        diffs.append((path, "type"))
    elif isinstance(a, dict):
        event = a.get("event", event) if path.startswith("/events") else event
        for k in sorted(set(a) | set(b)):
            sub = f"{path}/{k}"
            if skip(sub, event):
                continue
            if k not in a or k not in b:
                diffs.append((sub, "missing"))
            else:
                walk(a[k], b[k], sub, diffs, event)
    elif isinstance(a, list):
        if len(a) != len(b):
            diffs.append((path, f"len {len(a)} {len(b)}"))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", diffs, event)
    elif a != b:
        diffs.append((path, f"{a} vs {b}"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stored-s3", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tmp = Path(a.out).parent / "stored_ogreedy.json"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    uri = f"s3://{os.environ['RECAL_BUCKET']}/{a.stored_s3}"
    subprocess.run(["aws", "s3", "cp", "--only-show-errors", uri, str(tmp)], check=True)
    diffs = []
    walk(json.loads(tmp.read_text()), json.loads(Path(a.new).read_text()), "", diffs)
    kinds = {}
    for path, why in diffs:
        kinds.setdefault(re.sub(r"\[\d+\]", "[]", path), []).append(why)
    result = {"identical": not diffs, "differing_leaves": len(diffs),
              "paths": {k: {"n": len(v), "first": v[0][:120]} for k, v in sorted(kinds.items())},
              "left_out": sorted(TIME_KEYS) + ["events[ef2_auto].s", "args.out", "git_commit"]}
    Path(a.out).write_text(json.dumps(result, indent=1))
    print("IDENTITY:", "identical" if not diffs else f"{len(diffs)} differing leaves")
    return 0 if not diffs else 1


if __name__ == "__main__":
    sys.exit(main())
