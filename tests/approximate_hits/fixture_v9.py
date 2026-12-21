"""Small synthetic worlds and a runner of the v9 configuration, for reproducibility tests.

golden/v9_small.json holds the result of the code at the v9 reference commit 6004cbf on these worlds
(python tests/approximate_hits/fixture_v9.py --write PATH, run in a checkout of that commit). The tests
compare the current code at default options against it exactly."""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np

# the v9 preset as explicit options (the same values as presets.V9; the reference commit has no --preset)
V9_CLI = [
    "--method", "ogreedy", "--cache-impl", "core", "--k", "10", "--target", "0.9", "--delta", "0.05", "--label", "served",
    "--bits", "4", "--f", "0.85", "--batch", "500", "--cal-span", "2000", "--cal-labels", "serve", "--start", "fit",
    "--shell-scope", "balls", "--shell-balls", "10", "--shell-range", "robust", "--core-ball-mode", "fit-m",
    "--core-ball-m", "64", "--core-ball-ef", "64", "--core-ball-scan-below", "1000", "--core-repeat-fast",
    "--core-insert-ef", "200", "--core-ef2", "2048", "--core-ef2-auto", "0.99", "--core-ef2-auto-n", "200",
    "--core-ef2-auto-every", "10", "--detect", "--audit-rate", "0.1", "--audit-target", "30", "--debt-budget", "60",
    "--debt-auto", "--debt-auto-rule", "var", "--debt-ref-sd", "0.163", "--debt-max-aim", "0.99", "--og-repop", "exchange",
    "--no-og-cand-audits", "--og-credit-mode", "split", "--og-credit-age", "--og-evict", "utility", "--og-admit-all", "20",
    "--og-admit-noevict", "--mini-cache-share", "0",
]
CELL = ["--R", "100", "--max-ball-k", "50", "--core-ef1", "32", "--budget", "0.1", "--stream", "trace", "--warmup", "1600",
        "--core-threads", "1", "--update-probe"]

N_DB, DIM, N_Q, N_REQ = 4000, 16, 300, 8000
N_INIT = 3500


def world(update=False, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(30, DIM)) * 3
    db = (centers[rng.integers(0, 30, N_DB)] + rng.normal(size=(N_DB, DIM))).astype(np.float32)
    q = (db[rng.integers(0, N_DB, N_Q)] + 0.3 * rng.normal(size=(N_Q, DIM))).astype(np.float32)
    zipf = 1.0 / np.arange(1, N_Q + 1) ** 0.8
    stream = rng.choice(N_Q, N_REQ, p=zipf / zipf.sum())
    d2 = ((q[:, None, :] - db[None, :, :]) ** 2).sum(-1)
    top = np.argsort(d2, axis=1)[:, :300].astype(np.int32)
    D = {"db": db, "q": q, "draw": np.random.default_rng(1).random(N_DB)}
    if not update:
        D["top"] = top[:, :100].copy()
        return D, stream
    initial = np.zeros(N_DB, bool)
    initial[:N_INIT] = True
    ins = np.arange(N_INIT, N_DB)
    dele = rng.choice(N_INIT, 500, replace=False)
    t = np.r_[np.linspace(2000, 6000, len(ins)).astype(int), np.linspace(2500, 6500, len(dele)).astype(int)]
    order = np.argsort(t, kind="stable")
    ev = {"t": t[order], "id": np.r_[ins, dele][order], "insert": np.r_[np.ones(len(ins), bool), np.zeros(len(dele), bool)][order]}
    D.update(rank=top, top=top, present=initial.copy(), initial=initial, events=ev)
    return D, stream


def run(variant, extra=(), parser=None):
    """variant: core_static | core_update | python_static. Returns the comparable summary of the run."""
    return summary(run_sim(variant, extra, parser)[1])


def run_sim(variant, extra=(), parser=None):
    """Same run; returns (the Sim, its result)."""
    from simulations.approximate_hits import online_sim as osim
    cli = ["--preset", "v9"] + list(V9_CLI) + CELL + list(extra)
    if variant == "python_static":
        cli += ["--cache-impl", "python"]
    args = (parser or osim.make_parser()).parse_args(cli)
    args.warmup = 1600
    args.response = "recal"
    osim.K_LIMIT[0] = args.max_ball_k
    D, stream = world(update=variant == "core_update")
    if variant == "python_static":
        args.core_ef2 = args.core_ef2_auto = 0
        args.core_repeat_fast = False
        args.shell_range = "minmax"
        args.core_ball_mode = "fit"
    if variant == "core_update":
        args.data_change = "churn"
        args.schedule = "gradual"
    sim = osim.Sim(D, stream, args)
    return sim, sim.run("ogreedy")


KEYS = ("t", "n", "served", "p", "served_retention_sum", "lambda", "memory", "cached", "entries", "audit_rate", "held", "debt", "aim",
        "fetched", "samp_fetched", "events")


def summary(res):
    cost = {k: v for k, v in res["cost"].items() if isinstance(v, (int, float)) and not k.endswith("_s")}
    return {"log": [{k: b[k] for k in KEYS} for b in res["log"]],
            "events": [{k: v for k, v in e.items() if k != "s"} for e in res["events"]],
            "cost": cost,
            "og": [{k: b[k] for k in ("t", "added", "evicted", "entries", "cached", "n_new")} for b in res["og_log"]]}


if __name__ == "__main__":
    out = {v: run(v) for v in ("core_static", "core_update", "python_static")}
    path = sys.argv[sys.argv.index("--write") + 1]
    Path(path).write_text(json.dumps(out))
    print("wrote", path)
