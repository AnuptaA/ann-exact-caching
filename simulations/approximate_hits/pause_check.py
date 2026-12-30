#!/usr/bin/env python3
"""Which ReCal runs would change if every pause lasted until the paused queries have made up for the debt?

Proposed rule (paper, the section on workload and data shifts): when ReCal resets its debt d (a debt-limit pause, or the hold
after a known data change), it serves no hits until the queries it sends to the backend in the meantime have made up for d.
Each such query returns the backend's result, whose recall is 1, i.e., 1 - T above the target T, so the pause must cover at
least d / (1 - T) queries. It also still covers at least the rest of the batch plus one full batch, as today. A run is unchanged
by the rule if, at every reset, today's pause already covers d / (1 - T) queries; otherwise the run changes from its first such
reset on and needs a rerun.

  python pause_check.py RUNS_DIR [--out pause_check.csv]

RUNS_DIR is any folder tree of ReCal run outputs; every ogreedy.json below it is read (e.g., a local copy of the results bucket).
Writes one CSV row per run that has at least one reset, and prints a summary per round folder. Runs without any reset are
counted but not listed. abstain_restart resets follow a whole calibration window without hits, so they never change.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def resets(run):
    """(kind, stream position, debt at the reset, queries that today's pause sends to the backend) for every debt reset."""
    args = run.get("args", {})
    log = run.get("log", [])
    batch = int(args.get("batch") or 1000)
    ends = [int(x["t"]) for x in log]
    out = []
    for e in run.get("events", []):
        kind = e.get("event")
        if kind == "debt_stop":
            t = int(e["t"])
            # the batch that holds the stop ends at the first logged batch end after t; its later queries and the whole next
            # batch go to the backend
            end = next((x for x in ends if x > t), t + 1)
            out.append(("pause", t, float(e["debt"]), (end - t - 1) + batch))
        elif kind == "known_change":
            t = int(e["t"])
            # the hold serves nothing in the batch that ends at t and resets the debt that the previous batch ended with
            prev = [x for x in log if int(x["t"]) < t]
            debt = float(prev[-1].get("debt", 0.0)) if prev else 0.0
            held = next((int(x.get("n", batch)) for x in log if int(x["t"]) == t), batch)
            out.append(("known_change", t, debt, held))
        elif kind == "abstain_restart":
            out.append(("abstain_restart", int(e["t"]), float(e.get("debt", 0.0)), float("inf")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--out", default="pause_check.csv")
    a = ap.parse_args()
    root = Path(a.runs)
    files = sorted(root.rglob("ogreedy.json"))
    if not files:
        sys.exit(f"no ogreedy.json below {root}")
    per_round = defaultdict(lambda: [0, 0, 0])      # runs, runs with a reset, runs that change
    rows = []
    for f in files:
        rel = f.parent.relative_to(root)
        rnd = rel.parts[0] if rel.parts else "."
        try:
            run = json.loads(f.read_text())
        except (OSError, ValueError) as err:
            print(f"skipped {rel}: {err}", file=sys.stderr)
            continue
        args = run.get("args", {})
        T = float(args.get("target", 0.9))
        rs = resets(run)
        per_round[rnd][0] += 1
        if not rs:
            continue
        per_round[rnd][1] += 1
        need = [r for r in rs if r[0] != "abstain_restart" and r[2] > (1 - T) * r[3]]
        if need:
            per_round[rnd][2] += 1
        first = min(need, key=lambda r: r[1]) if need else None
        rows.append({
            "run": str(rel), "k": args.get("k"), "target": T, "batch": args.get("batch"),
            "pauses": sum(r[0] == "pause" for r in rs), "known_change_holds": sum(r[0] == "known_change" for r in rs),
            "abstain_restarts": sum(r[0] == "abstain_restart" for r in rs),
            "largest_debt_at_reset": round(max(r[2] for r in rs), 2),
            "covered_today_at_that_reset": round(max(rs, key=lambda r: r[2])[3] * (1 - T), 2),
            "changes": bool(need), "first_change_at": first[1] if first else "",
            "longer_pause_queries": round(max(r[2] / (1 - T) - r[3] for r in need), 1) if need else 0,
        })
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["run"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(files)} runs read; {sum(v[1] for v in per_round.values())} with a debt reset; "
          f"{sum(v[2] for v in per_round.values())} would change; details in {a.out}")
    for rnd, (n, with_reset, change) in sorted(per_round.items()):
        if with_reset:
            print(f"  {rnd}: {n} runs, {with_reset} with a reset, {change} would change")


if __name__ == "__main__":
    main()
