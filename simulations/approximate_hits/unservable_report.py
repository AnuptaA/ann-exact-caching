"""Summary of a ReCal run on the unservable stream: post-shift hit rate, recall of hits and debt against the budget B.

  python unservable_report.py --run <ogreedy.json> --prep <prep> --out <report.json>

The stream construction is verified by unservable_stream.check (a violation stops the step). The behavioral expectations (hit rate
toward zero, recall of hits at the target, debt below B) are only flagged in the report."""
import argparse
import json
from pathlib import Path

from simulations.approximate_hits import unservable_stream

WINDOW = 5000
NEAR_ZERO = 0.05


def post_shift_windows(log: list, start: int) -> list:
    """Hit rate and recall of hits over consecutive blocks of about WINDOW requests from the shift on."""
    rows = [b for b in log if b["t"] - b["n"] >= start]
    windows, cur = [], dict(n=0, served=0, ret=0.0, ret_exact=0.0)
    for b in rows:
        cur["n"] += b["n"]
        cur["served"] += b["served"]
        cur["ret"] += b["served_retention_sum"]
        cur["ret_exact"] += b["served_retention_exact_sum"]
        if cur["n"] >= WINDOW:
            windows.append(cur)
            cur = dict(n=0, served=0, ret=0.0, ret_exact=0.0)
    if cur["n"]:
        windows.append(cur)
    return [dict(n=w["n"], hit_rate=w["served"] / w["n"], served=w["served"],
                 recall=w["ret"] / w["served"] if w["served"] else None,
                 recall_exact=w["ret_exact"] / w["served"] if w["served"] else None) for w in windows]


def summarize(res: dict) -> dict:
    target = res["args"]["target"]
    start = res["phase_start"]
    log = res["log"]
    post = [b for b in log if b["t"] - b["n"] >= start]
    pre = [b for b in log if b["t"] <= start]
    n_post = sum(b["n"] for b in post)
    served = sum(b["served"] for b in post)
    ret = sum(b["served_retention_sum"] for b in post)
    budget_events = [e["B"] for e in res["events"] if e["event"] == "debt_budget"]
    budget = budget_events[-1] if budget_events else res["args"]["debt_budget"]
    stops = [e for e in res["events"] if e["event"] == "debt_stop" and e["t"] >= start]
    debts = [b["debt"] for b in post] + [e["debt"] for e in stops]
    windows = post_shift_windows(log, start)
    out = {
        "phase_start": start,
        "target": target,
        "pre_hit_rate": sum(b["served"] for b in pre) / max(sum(b["n"] for b in pre), 1),
        "post_requests": n_post,
        "post_hit_rate": served / max(n_post, 1),
        "post_recall_of_hits": ret / served if served else None,
        "post_recall_of_hits_exact": sum(b["served_retention_exact_sum"] for b in post) / served if served else None,
        "windows": windows,
        "debt_budget": budget,
        "max_debt": max(debts) if debts else 0.0,
        "debt_stops": len(stops),
    }
    last = windows[-1] if windows else None
    out["flags"] = {
        "hit_rate_near_zero": bool(last is not None and last["hit_rate"] < NEAR_ZERO),
        "recall_at_target": bool(served == 0 or ret / served >= target),
        "debt_below_budget": bool(out["max_debt"] < budget),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--prep", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    check = unservable_stream.check(args.prep)
    report = dict(summarize(json.loads(args.run.read_text())), stream=check)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "windows"}))


if __name__ == "__main__":
    main()
