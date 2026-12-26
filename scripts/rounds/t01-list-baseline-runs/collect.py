"""List, or stage for upload, the full-stream baseline runs on this machine.

Covers the Aker and Proximity+ tuning folders (prefix and full-stream runs), the tuned-setting files and the QVCache result
folders (prefix and full-stream runs, region counts, final results). Result JSON and text only: no arrays, logs, per-query
files or timings. Skipped: dry folders, anything with 'tripclick' in its path or content, and files that look like
credentials. The manifest lists every file that goes (path, size) and every file that is skipped for a content reason."""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RES = Path(common.RES)
ROOT_GLOBS = ("baselines/aker_tune_*", "baselines/tuned*", "qvcache_det*")
KEEP_SUFFIX = {".json", ".txt"}
KEEP_NAMES = {"POOL_FRAC"}
SKIP_PREFIX = ("timed_",)
MAX_FILE_BYTES = 5_000_000
MAX_TOTAL_BYTES = 2_000_000_000
NAME_FLAGS = re.compile(r"secret|credential|token|\.env|\.pem|id_rsa|passw", re.I)
CONTENT_FLAGS = [
    ("tripclick", re.compile(rb"tripclick", re.I)),
    ("aws_key", re.compile(rb"AKIA[0-9A-Z]{16}")),
    ("private_key", re.compile(rb"BEGIN [A-Z ]*PRIVATE KEY")),
    ("secret_assignment", re.compile(rb"(?i)(secret[_-]?access[_-]?key|api[_-]?key|password|passwd|auth[_-]?token)[\"']?\s*[=:]\s*[\"']?[A-Za-z0-9/+_-]{8,}")),
]


def roots() -> list[Path]:
    return sorted(p for pat in ROOT_GLOBS for p in RES.glob(pat) if p.is_dir())


def skipped_dir(name: str) -> bool:
    return "dry" in name.lower() or "tripclick" in name.lower() or name.startswith(".")


def candidates():
    """(path, reason) for every file of the roots; reason is None for a candidate."""
    for root in roots():
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(RES)
            if any(skipped_dir(part) for part in rel.parts[:-1]) or "tripclick" in path.name.lower():
                yield path, "path"
            elif NAME_FLAGS.search(path.name):
                yield path, "name_flag"
            elif path.name.startswith(SKIP_PREFIX):
                yield path, "timed_file"
            elif path.suffix not in KEEP_SUFFIX and path.name not in KEEP_NAMES and not path.name.startswith(("TUNED", "REFINED", "CELL_")):
                yield path, "type"
            elif path.stat().st_size > MAX_FILE_BYTES:
                yield path, "size"
            else:
                yield path, None


def content_flag(path: Path):
    if path.stat().st_size == 0:
        return None
    data = path.read_bytes()
    return next((name for name, rx in CONTENT_FLAGS if rx.search(data)), None)


def plan():
    keep, skipped, by_reason = [], [], {}
    for path, reason in candidates():
        size = path.stat().st_size
        if reason is None:
            reason = content_flag(path)
        if reason is None:
            keep.append((path, size))
        else:
            slot = by_reason.setdefault(reason, dict(files=0, bytes=0))
            slot["files"] += 1
            slot["bytes"] += size
            if reason not in ("type", "timed_file"):
                skipped.append((path, size, reason))
    return keep, skipped, by_reason


def tuning_structure(keep):
    """Per Aker tuning folder: full-stream run files (trace_b<b>) against prefix run files (trace_b<b>_pre)."""
    out = {}
    for path, _ in keep:
        rel = path.relative_to(RES).parts
        if len(rel) >= 5 and rel[0] == "baselines" and rel[1].startswith("aker_tune_") and rel[3].startswith("trace_b") \
                and len(rel) == 5 and rel[4].endswith(".json") and rel[4] not in ("CALIB.json", "STAMP.json", "calib_run.json"):
            slot = out.setdefault("/".join(rel[1:4]), dict(runs=0))
            slot["runs"] += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["list", "copy"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keep, skipped, by_reason = plan()
    total = sum(size for _, size in keep)
    summary = dict(machine_res=str(RES), files=len(keep), bytes=total, skipped_by_reason=by_reason,
                   flagged=[dict(path=str(p.relative_to(RES)), size=s, reason=r) for p, s, r in skipped],
                   tuning_folders=tuning_structure(keep))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "manifest.tsv").write_text("".join(f"{p.relative_to(RES)}\t{s}\n" for p, s in keep))
    print(f"{len(keep)} files, {total} bytes, skipped {by_reason}", flush=True)
    if a.mode == "copy":
        if total > MAX_TOTAL_BYTES:
            print(f"{total} bytes is over the {MAX_TOTAL_BYTES} limit", flush=True)
            return 1
        for path, _ in keep:
            dst = out / "files" / path.relative_to(RES)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
