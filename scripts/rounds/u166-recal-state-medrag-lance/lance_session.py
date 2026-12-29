"""LanceDB-alone reference check and the speedup summary of the u166 round.

  lance_session.py reference <cell> <new depth json> <out> enforce|report
  lance_session.py summary <cell> <new depth json> <timed ogreedy> <state report> <out>"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from simulations.approximate_hits import lance_report, miss_fetch  # noqa: E402

LIMIT = 0.03
RES = "simulations/approximate_hits/results"
# figure data (data_v2.py LANCE13, 1%): cell -> (speedup_rule, composed_ms_rule, lance_normal_ms); None where not at hand
OLD = {"medrag-ip-100k": (3.811, 40.2, 153.2)}


def old_doc(cell: str) -> dict:
    doc, _ = lance_report.first_json(lance_report.depth_candidates(REPO / RES, cell))
    if doc is None:
        raise SystemExit(f"no earlier LanceDB depth-latency file for {cell}")
    return doc


def reference(cell: str, new: Path, out: Path, enforce: bool) -> int:
    try:
        old_ms = old_doc(cell)["queries"]["normal"]["mean_ms"]
    except (SystemExit, KeyError):
        old_ms = OLD[cell][2]
    queries = json.loads(new.read_text())["queries"]
    new_ms = queries["normal"]["mean_ms"]
    diff = new_ms / old_ms - 1.0
    ok = abs(diff) <= LIMIT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"old_ms": old_ms, "new_ms": new_ms, "diff": diff, "within_limit": ok}, indent=1))
    print(f"TIMING REFERENCE: {cell} LanceDB alone old {old_ms:.3f} ms, new {new_ms:.3f} ms, difference {diff:+.2%}")
    if enforce and not ok:
        print("WAKE: TIMING (LanceDB alone more than 3% off its earlier timing; the round stops before ReCal runs)")
        return 1
    return 0


def summary(cell: str, new: Path, timed: Path, state: Path, out: Path) -> int:
    queries = json.loads(new.read_text())["queries"]
    normal, deep = queries["normal"]["mean_ms"], queries["deep_R100"]["mean_ms"]
    run = json.loads(timed.read_text())
    hit = lance_report.run_stats(timed)["hit"]
    cache_ms = sum(run["timing"]["dt_ms"]) / len(run["timing"]["dt_ms"])
    rule = miss_fetch.mode(normal, deep)
    res = {"cell": cell, "lance_normal_ms": normal, "lance_deep_ms": deep, "rule": rule, "hit": hit, "cache_ms": cache_ms}
    for name in ("auto", "sync", "background"):
        ms = miss_fetch.composed_ms(hit, cache_ms, normal, deep, name)
        res[f"composed_ms_{name}"] = ms
        res[f"speedup_{name}"] = normal / ms
    rows = json.loads(state.read_text())["rows"] if state.exists() else []
    res["sum_over_M"] = [r["sum_over_original"] for r in rows]
    res["old_speedup_rule"], res["old_composed_ms_rule"], res["old_lance_normal_ms"] = OLD[cell]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"TIMED CELL: {cell} ReCal {res['composed_ms_auto']:.2f} ms, LanceDB alone {normal:.2f} ms, speedup "
          f"{res['speedup_auto']:.3f}x ({rule}); old {OLD[cell][0]:.3f}x; hit {hit:.4f}; "
          f"(state + charged)/M {res['sum_over_M']}")
    return 0


if __name__ == "__main__":
    cmd, cell = sys.argv[1], sys.argv[2]
    if cmd == "reference":
        sys.exit(reference(cell, Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5] == "enforce"))
    sys.exit(summary(cell, Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6])))
