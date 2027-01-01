"""Records data/table_workloads.json and data/table_lance.json (every table cell with its source run).

Run with RECAL_SOURCE=bucket and RECAL_BUCKET set. RECAL_STREAMS (optional) is the folder with each
workload's streams, laid out as described in repeats.py; it fills the Repeats column.
"""
import json
import os
from pathlib import Path

import check_round as cr
import data_v2 as D
import repeats
from preview_common import ORDER, T, TOL
import paper_figs_ours_v2 as F  # noqa: E402

HERE = Path(__file__).resolve().parent
TEX_WORKLOADS = {
    "spacev-aker-0.6": dict(repeats="6.6", recall="0.918--0.950", below="1 of 192"),
    "spacev-aker-0.99": dict(repeats="37.6", recall="0.913--0.924", below="1 of 192"),
    "triviaqa-ip-0.6": dict(repeats="22.0", recall="0.916--0.921", below="1 of 192"),
    "triviaqa-ip-0.99": dict(repeats="56.5", recall="0.915--0.920", below="0 of 192"),
    "rc-diffusiondb": dict(repeats="18.1", recall="0.915--0.923", below="1 of 192"),
    "medrag-ip-100k": dict(repeats="0", recall="0.915--0.918", below="0 of 144"),
}
LABELS = {cell: name for name, cell, _ in ORDER}
EARLY_STATE = (D.U098, D.U100)
U207, U217 = "u207-v14-untimed-spacev", "u217-v14-untimed-laion"
PENDING = {(c, b): (U207, "spacev") for c, b in
           [("spacev-aker-0.6", 0.1), ("spacev-aker-0.99", 0.03), ("spacev-aker-0.99", 0.1)]}
PENDING.update({("rc-diffusiondb", b): (U217, "laion") for b in (0.01, 0.03, 0.1)})


def run_row(key):
    d = D.jget(key)
    if not d or "log" not in d:
        return None
    st = cr.run_stats(d)
    rnd = key.replace(D.P, "").split("/")[0]
    return dict(file=key.replace(D.P, ""), round=rnd, state_counted=rnd.startswith("u"), hit=st["hit"],
                recall=st["rec"], below=len(st["below"]), windows=st["nw"])


def pick(keys):
    for key in keys:
        row = run_row(key)
        if row:
            return row
    return None


def old_keys(cell, b, seed):
    return [f"{D.P}{r}/{i}/{cell}_b{b:g}_s{seed}/ogreedy.json" for r, i in D.HEAD13[cell]]


def early_keys(cell, b, seed):
    if D.STATE_HEAD.get((cell, b), (None,))[0] in EARLY_STATE:
        return D.head_key(cell, b, seed)
    return old_keys(cell, b, seed)


def pending_key(cell, b, seed):
    if (cell, b) not in PENDING:
        return []
    rnd, inst = PENDING[(cell, b)]
    return [f"{D.P}{rnd}/{inst}/{cell}_b{b:g}_s{seed}/ogreedy.json"]


def workload_runs():
    rows = []
    for _, cell, _ in ORDER:
        for b in D.GRID_BUDGETS[cell]:
            for seed in range(3):
                rows.append(dict(cell=cell, budget=b, seed=seed,
                                 older=pick(old_keys(cell, b, seed)),
                                 early_state=pick(early_keys(cell, b, seed)),
                                 final=pick(D.head_key(cell, b, seed)),
                                 pending=pick(pending_key(cell, b, seed))))
    return rows


def lance_rows():
    reports = F.lance_by_cell()
    base = F.lance_baselines()
    rows = []
    for name, cell, _ in ORDER:
        for b in sorted(b for (c, b) in reports if c == cell):
            r = reports[(cell, b)]
            br = base.get((cell, b), {})
            systems = {}
            for k in ("aker", "prox", "qvcache"):
                if f"{k}_hit" in br:
                    systems[k] = dict(hit=float(br[f"{k}_hit"]), cache_ms=float(br[f"{k}_cache_ms"]),
                                      recall=float(br[f"{k}_recall_vs_lancedb"]))
            rows.append(dict(cell=cell, workload=name, budget=b, source=r.get("key") or r.get("round"), normal_ms=r["normal_ms"],
                             recal_speedup=r["speedup_rule"], recal_hit=r["hit_rate"],
                             recal_recall=r["seeds"]["0"]["recall_of_hits"], baselines=systems))
    return rows


def main():
    streams = os.environ.get("RECAL_STREAMS")
    shares = repeats.repeat_shares(Path(streams)) if streams else None
    wl = dict(target=T, tolerance=TOL, labels=LABELS, tex=TEX_WORKLOADS, runs=workload_runs(),
              repeats=shares)
    (HERE / "data" / "table_workloads.json").write_text(json.dumps(wl, indent=1) + "\n")
    lance = dict(target=T, tolerance=TOL, rows=lance_rows())
    (HERE / "data" / "table_lance.json").write_text(json.dumps(lance, indent=1) + "\n")


if __name__ == "__main__":
    main()
