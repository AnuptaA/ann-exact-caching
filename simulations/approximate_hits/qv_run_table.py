#!/usr/bin/env python3
"""Table of the deterministic QVCache runs of cells: prefix runs (*_q40000.json) and full-stream runs (full_*.json) with their
retention and hit rate, to see which settings met a target on which part of the stream.

  python3 simulations/approximate_hits/qv_run_table.py CELL:BUDGET [...] --out table.json
"""
import argparse
import json
from pathlib import Path

from qv_sweep import RES


def rows(w: str, b: str) -> list[dict]:
    out = []
    for f in sorted((RES / w / f"b{b}" / "runs").glob("*.json")):
        if f.name.endswith(".perq.json") or f.name.startswith(("timed_", "first_full_")):
            continue
        run = json.loads(f.read_text())
        kind = "full" if f.name.startswith("full_") else "prefix"
        tag = f.stem[len("full_"):] if kind == "full" else f.stem.removesuffix("_q40000")
        out.append(dict(kind=kind, setting=tag, retention=run["retention"], hit_rate=run["hit_rate"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    table = {c: rows(*c.split(":")) for c in a.cells}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(table, indent=1))
    for c, r in table.items():
        print(c, f"{sum(x['kind'] == 'prefix' for x in r)} prefix runs, {sum(x['kind'] == 'full' for x in r)} full runs")


if __name__ == "__main__":
    main()
