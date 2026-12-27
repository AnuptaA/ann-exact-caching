"""Read-only: numbers of the full-stream QVCache run files of one cell (first_full_* and full_*), written as one JSON.

Per file: name, size and, when present, hit rate, retention, capacity, regions charged, max regions, regions at the end, vectors in
the cache. No ids, texts or arrays. Starts no run and changes nothing."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

KEYS = ("hit_rate", "retention", "seconds", "vectors_in_cache")


def summarize(path: Path) -> dict:
    row = {"name": path.name, "size": path.stat().st_size}
    try:
        run = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        return dict(row, error=type(err).__name__)
    args = run.get("args") or {}
    row.update({k: run.get(k) for k in KEYS})
    row.update({k: args.get(k) for k in ("capacity", "regions_charged", "max_regions", "pca_dim", "buckets")})
    row["regions_end"] = (run.get("pca_regions") or {}).get("end")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True, help="results folder name under the machine results root")
    ap.add_argument("--cell", required=True)
    ap.add_argument("--budget", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cell_dir = Path(common.RES) / a.res / a.cell / f"b{a.budget}"
    runs = cell_dir / "runs"
    files = sorted(p for p in runs.glob("*full_*.json") if p.name.startswith(("first_full_", "full_")))
    cell = json.loads((cell_dir / "cell.json").read_text())
    out = {"cell": a.cell, "budget": a.budget, "budget_bytes": cell.get("budget_bytes"), "dim": cell.get("dim"),
           "coord_bytes": cell.get("native_coord_bytes"), "files": [summarize(p) for p in files]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{len(files)} files; {a.out}")


if __name__ == "__main__":
    main()
