"""Prints the LaTeX rows of tab:eval-ablation, tab:eval-tk, tab:lance and tab:workloads.

Usage: python tables_tex.py {ablation,tk,lance,workloads,all} [--set final|early_state|older]
                                                              [--streams DIR]
                                                              [--round twice|once]
Ablation and tk read the figure snapshots (data/results_eval-*.json); lance and workloads read
data/table_lance.json and data/table_workloads.json (recorded by make_tables.py). --streams
recomputes the Repeats column from the workload streams (see repeats.py) instead of the recorded one.
--round once (default) rounds the unrounded value a single time, half up;
--round twice rounds ratios and shares in two steps, as the earlier published cells were.
"""
import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import preview_c as C
import repeats
from preview_common import D, ORDER, T, TOL
import paper_figs_ours_v2 as F  # noqa: E402

HERE = Path(__file__).resolve().parent
VARIANT_LABELS = {
    "nodebt": "no debt tracking", "ballk": "balls of size $K$ only", "bestball": "best ball only",
    "nocal": "no recalibration", "nocalib": "no calibration", "noshell": "no shells",
    "sq4": "ReCal's own shell codes", "oracle": "oracle (reference)", "exact": "exact backend (reference)",
}
VECTORS = {
    "spacev-aker-0.6": "10M $\\times$ 100-D", "spacev-aker-0.99": "10M $\\times$ 100-D",
    "triviaqa-ip-0.6": "10M $\\times$ 769-D", "triviaqa-ip-0.99": "10M $\\times$ 769-D",
    "rc-diffusiondb": "9.6M $\\times$ 512-D", "medrag-ip-100k": "23.9M $\\times$ 769-D",
}
WORKLOAD_NAMES = {
    "spacev-aker-0.6": "SPACEV 0.6", "spacev-aker-0.99": "SPACEV 0.99", "triviaqa-ip-0.6": "TriviaQA 0.6",
    "triviaqa-ip-0.99": "TriviaQA 0.99", "rc-diffusiondb": "LAION", "medrag-ip-100k": "MedRAG",
}
DAGGER = "$\\dagger$"
ROUND = {"mode": "once"}
RAW = {}


def round_half_up(x: float, digits: int) -> str:
    return str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def round_cell(x: float, first: int, second: int) -> str:
    """Half-up rounding in one step (default) or, with --round twice, in two"""
    if ROUND["mode"] == "once":
        return round_half_up(x, second)
    step = Decimal(repr(x)).quantize(Decimal(1).scaleb(-first), ROUND_HALF_UP)
    return str(step.quantize(Decimal(1).scaleb(-second), ROUND_HALF_UP))


def ratio_cell(ratio: float) -> str:
    return "$>$50" if ratio > 50 else round_cell(ratio, 2, 1)


def ablation_cells() -> dict:
    """{row label: [cell per workload]}, first row is ReCal's hit rate"""
    full = {t: C.run_stats(D.ablation_run(ds, cell, "final")) for t, cell, ds in C.ABL_WORK}
    rows = {"ReCal's hit rate": [f"{round_half_up(100 * full[t]['hit'], 1)}\\%" for t, _, _ in C.ABL_WORK]}
    RAW["ablation"] = {"ReCal's hit rate": [f"{100 * full[t]['hit']:.3f}" for t, _, _ in C.ABL_WORK]}
    for key in VARIANT_LABELS:
        cells, raw = [], []
        for t, cell, ds in C.ABL_WORK:
            r = C.run_stats(D.ablation_run(ds, cell, key))
            raw.append(f"{100 * r['hit'] / full[t]['hit']:.3f}")
            share = round_cell(100 * r["hit"] / full[t]["hit"], 1, 0)
            cells.append(share + (DAGGER if abs(r["ret"] - full[t]["ret"]) > 0.01 else ""))
        rows[VARIANT_LABELS[key]] = cells
        RAW["ablation"][VARIANT_LABELS[key]] = raw
    return rows


def print_ablation() -> None:
    rows = ablation_cells()
    for label, cells in rows.items():
        print(f"{label} & " + " & ".join(cells) + " \\\\")
        print("% raw " + " ".join(RAW["ablation"][label]))


def t_row(ds: str, cell: str) -> list:
    out, raw = [], []
    for x in D.TS:
        recal = F.sweep_point("t", ds, cell, "recal", x)
        base = C.best_base("t", ds, cell, [x]).get(x)
        out.append(ratio_cell(recal[0] / base[0]))
        raw.append(f"{recal[0] / base[0]:.3f}")
    RAW.setdefault("t", {})[cell] = raw
    return out


def k_row(ds: str, cell: str) -> list:
    out, raw = [], []
    for x in D.KS:
        if (cell, x) in F.K_STATE_OVER:
            out.append("$*$")
            raw.append("*")
            continue
        recal = F.sweep_point("k", ds, cell, "recal", x)
        hits = []
        for sk in ("aker", "prox", "qvcache"):
            p = C.k_point(ds, cell, sk, x)
            if p and p[1] >= T - TOL - 1e-9:
                hits.append(p[0])
        out.append(ratio_cell(recal[0] / max(hits)))
        raw.append(f"{recal[0] / max(hits):.3f}")
    RAW.setdefault("k", {})[ds + cell] = raw
    return out


def tk_cells() -> dict:
    t_block = {WORKLOAD_NAMES[cell]: t_row(ds, cell) for _, cell, ds in ORDER}
    k_block = {name: k_row(ds, cell) for name, cell, ds in C.KCELLS}
    return dict(t=t_block, k=k_block)


def print_tk() -> None:
    cells = tk_cells()
    for (_, cell, _), (name, row) in zip(ORDER, cells["t"].items()):
        print(f"{name} & " + " & ".join(row) + " \\\\")
        print("% raw " + " ".join(RAW["t"][cell]))
    print("-- K block")
    for (_, cell, ds), (name, row) in zip(C.KCELLS, cells["k"].items()):
        print(f"{name} & " + " & ".join(row) + " \\\\")
        print("% raw " + " ".join(RAW["k"][ds + cell]))


def lance_cells() -> list:
    rows = json.loads((HERE / "data" / "table_lance.json").read_text())["rows"]
    out = []
    for _, cell, _ in ORDER:
        parts, raw = [], []
        for r in sorted((r for r in rows if r["cell"] == cell), key=lambda r: r["budget"]):
            normal = r["normal_ms"]
            best = [normal / (b["cache_ms"] + (1 - b["hit"]) * normal)
                    for b in r["baselines"].values() if b["recall"] >= T - TOL - 1e-9]
            parts += [f"{round_half_up(r['recal_speedup'], 2)}$\\times$",
                      f"{round_half_up(max(best), 2)}$\\times$" if best else "--"]
            raw += [f"{r['recal_speedup']:.3f}", f"{max(best):.3f}" if best else "--"]
        RAW.setdefault("lance", {})[cell] = raw
        out.append((WORKLOAD_NAMES[cell], parts))
    return out


def print_lance() -> None:
    for (_, cell, _), (name, parts) in zip(ORDER, lance_cells()):
        print(f"{name} & " + " & ".join(parts) + " \\\\")
        print("% raw " + " ".join(RAW["lance"][cell]))
    rows = json.loads((HERE / "data" / "table_lance.json").read_text())["rows"]
    recalls = [r["recal_recall"] for r in rows]
    print(f"-- recall of hits {round_half_up(min(recalls), 3)} to {round_half_up(max(recalls), 3)}")


def workload_cells(run_set: str, streams: Path | None) -> list:
    data = json.loads((HERE / "data" / "table_workloads.json").read_text())
    shares = repeats.repeat_shares(streams) if streams else data["repeats"]
    out = []
    for _, cell, _ in ORDER:
        runs = []
        runs = [r[run_set] for r in data["runs"] if r["cell"] == cell]
        rec = [r["recall"] for r in runs]
        below = sum(r["below"] for r in runs)
        windows = sum(r["windows"] for r in runs)
        share = "--" if shares is None else ("0" if shares[cell] == 0 else round_half_up(100 * shares[cell], 1))
        out.append((WORKLOAD_NAMES[cell], VECTORS[cell], share, f"{round_half_up(min(rec), 3)}--{round_half_up(max(rec), 3)}",
                    f"{below} of {windows}", len(runs)))
    return out


def print_workloads(run_set: str, streams: Path | None) -> None:
    for name, vec, share, rec, below, n in workload_cells(run_set, streams):
        print(f"{name} & {vec} & {share}\\% & {rec} & {below} \\\\  % {n} runs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("table", choices=["ablation", "tk", "lance", "workloads", "all"])
    ap.add_argument("--set", default="final", choices=["final", "early_state", "older"])
    ap.add_argument("--streams", type=Path)
    ap.add_argument("--round", default="once", choices=["once", "twice"])
    a = ap.parse_args()
    ROUND["mode"] = a.round
    for name, fn in [("ablation", print_ablation), ("tk", print_tk), ("lance", print_lance),
                     ("workloads", lambda: print_workloads(a.set, a.streams))]:
        if a.table in (name, "all"):
            print(f"% tab:{name}")
            fn()


if __name__ == "__main__":
    main()
