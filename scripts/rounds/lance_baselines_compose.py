"""Compose the LanceDB baseline speedups from the lance_baselines rounds.

  python scripts/rounds/lance_baselines_compose.py --root RUNS_FINAL --rounds R1 R2 ... --old item5_lance_baselines.csv --out DIR

--root is a local copy of runs/final of the results bucket. Per cell and baseline: hit rate and recall of hits against LanceDB's
answers, charge as a share of the budget, cache-path time and speedup (LanceDB alone / (cache path + miss rate x LanceDB alone)).
Cache-path time is the one of the setting's timed run: the old table's value for the stored setting, the timed-new step's for
a changed one. Writes DIR/lance_baselines_new.csv and .json.
"""
import argparse
import csv
import json
from pathlib import Path

MODES = ("aker", "prox", "qvcache")


def find(root: Path, rounds: list, cell: str, budget: float, kind: str):
    name = f"{cell}_b{budget:g}_{kind}"
    for rnd in rounds:
        hits = sorted((root / rnd).glob(f"*/{name}/result.json"))
        if hits:
            return json.loads(hits[0].read_text())
    return None


def unpack(mode: str, aker: dict, qv: dict, timed: dict) -> dict:
    if mode == "qvcache":
        sel, stored, passed, changed = qv["selected"], qv["stored"], qv["passed"], qv["changed"]
        new = timed["timed"].get("qvcache") if timed else None
        return dict(hit=sel["hit"], recall=sel["recall_of_hits"], charge=sel["charge_ratio"], passed=passed, changed=changed,
                    setting=sel["setting"], stored_setting=stored["setting"], stored_hit=stored["lance_hit"],
                    stored_recall=stored["lance_recall"], new_cache_ms=new["cache_path_ms"] if new else None)
    res = aker["modes"][mode]
    sel = res["selected"] or max(res["tried"], key=lambda r: r["recall_of_hits"])
    stored = res["stored"]
    first = res["tried"][0]
    new = timed["timed"].get(mode) if timed else None
    return dict(hit=sel["hit"], recall=sel["recall_of_hits"], charge=sel["charge_ratio"], passed=res["passed"],
                changed=res["changed"], setting=f"{sel['series']}_{sel['x']:g}", stored_setting=f"{stored['series']}_{stored['x']:g}",
                stored_hit=first["hit"], stored_recall=first["recall_of_hits"], new_cache_ms=new["cache_path_ms"] if new else None)


def compose(old: dict, row: dict, mode: str) -> dict:
    lance_ms = float(old["lance_alone_ms"])
    cache_ms = row["new_cache_ms"] if row["changed"] and row["new_cache_ms"] is not None else float(old[f"{mode}_cache_path_ms"])
    composed = cache_ms + (1 - row["hit"]) * lance_ms
    return dict(row, cache_path_ms=cache_ms, composed_ms=composed, speedup=lance_ms / composed,
                old_hit=float(old[f"{mode}_hit"]), old_recall_diskann=float(old[f"{mode}_recall_vs_diskann"]),
                old_speedup=float(old[f"{mode}_speedup"]), needs_timed_run=bool(row["changed"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--rounds", nargs="+", required=True)
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    old_rows = {(r["cell"], float(r["budget"])): r for r in csv.DictReader(open(a.old))}
    out = []
    for (cell, budget), old in sorted(old_rows.items()):
        aker = find(a.root, a.rounds, cell, budget, "lance_aker")
        qv = find(a.root, a.rounds, cell, budget, "lance_qv")
        if aker is None or qv is None:
            continue
        timed = find(a.root, a.rounds, cell, budget, "lance_timed_new")
        for mode in MODES:
            row = compose(old, unpack(mode, aker, qv, timed), mode)
            out.append(dict(cell=cell, budget=budget, baseline=mode, lance_alone_ms=float(old["lance_alone_ms"]), **row))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "lance_baselines_new.json").write_text(json.dumps(out, indent=1))
    cols = list(out[0]) if out else []
    with open(a.out / "lance_baselines_new.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in out:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"{len(out)} rows")


if __name__ == "__main__":
    main()
