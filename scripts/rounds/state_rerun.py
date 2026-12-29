"""Shared helpers for the rounds that rerun a source round's ReCal jobs with the complete state taken out of the budget.

A rerun job is the source job with only budget=, out= (and, for seeds the source did not run, seed= and the name suffix)
changed. The state subtracted per group is a table of bytes read from the source runs; the margin is a share of it."""
import importlib.util
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import common

# dataset -> (database size, bytes per vector in M)
GEOMETRY = {"spacev": (10_000_000, 100), "medrag": (23_888_832, 3076), "triviaqa": (10_000_000, 3076),
            "laion": (9_646_707, 2048)}
SEED_RE = re.compile(r"_s(\d+)$")


def load_source(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_") + "_src", Path(__file__).parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def group_of(name):
    return SEED_RE.sub("", name)


def get_set(sets, key):
    return next((s.split("=", 1)[1] for s in sets if s.startswith(f"{key}=")), None)


def geometry(dataset, name=""):
    """(database size, bytes per vector); scaling prefixes carry their size in the name as -n<size>."""
    n_db, vec_bytes = GEOMETRY[dataset]
    m = re.search(r"-n(\d+)", name)
    return (int(m.group(1)) if m else n_db), vec_bytes


def reduced_budget(budget, state_bytes, growth, dataset, name=""):
    n_db, vec_bytes = geometry(dataset, name)
    return budget - state_bytes * (1 + growth) / (n_db * vec_bytes)


def with_seeds(name, sets, seeds):
    """The source job once per seed: the source's own seed is the template."""
    m = SEED_RE.search(name)
    if m is None:
        return [(name, sets)]
    out = []
    for seed in seeds:
        new_sets = [f"seed={seed}" if s.startswith("seed=") else s for s in sets]
        out.append((SEED_RE.sub(f"_s{seed}", name), new_sets))
    return out


def rewrite(sets, budget, run, dataset, name):
    out = f"out={common.RUNS / run / dataset / name}"
    return [f"budget={budget:.9f}" if s.startswith("budget=") else out if s.startswith("out=") else s for s in sets]


def complete_state(run_json, vec_bytes):
    """Parts and total (bytes) of the batch with the largest working state plus the batch misses' vectors."""
    best = dict(total=0)
    for e in run_json["log"]:
        aux = e.get("aux_bytes")
        if not aux:
            continue
        parts = {k: aux.get(k, 0) for k in common.WORKING_STATE}
        parts["miss_vectors"] = (e["n"] - e["served"]) * vec_bytes
        total = sum(parts.values())
        if total > best["total"]:
            best = dict(parts, total=total)
    return best


def charged_bytes(run_json):
    return max((sum(e["charged_bytes"].values()) for e in run_json["log"] if e.get("charged_bytes")), default=0)


def report_row(run_dir, dataset, original_budget, subtracted):
    """One job's reduced budget, charged bytes and complete state against the original M; None without the run."""
    path = Path(run_dir) / "ogreedy.json"
    if not path.exists():
        return None
    n_db, vec_bytes = geometry(dataset, Path(run_dir).name)
    m_bytes = original_budget * n_db * vec_bytes
    run = json.loads(path.read_text())
    state = complete_state(run, vec_bytes)
    charged = charged_bytes(run)
    budget_vec = next(e["aux"]["budget_vec"] for e in run["og_log"] if e.get("aux") and "budget_vec" in e["aux"])
    return dict(job=Path(run_dir).name, original_budget_bytes=m_bytes, state_subtracted_bytes=subtracted,
                reduced_budget_bytes=budget_vec * vec_bytes, charged_bytes=charged, state_bytes=state["total"],
                state_parts=state, sum_over_original=(charged + state["total"]) / m_bytes,
                over_by_bytes=max(0.0, charged + state["total"] - m_bytes))


def with_seeds_step(name, cmd, seeds):
    """The source step once per seed: --seed and the name suffix change."""
    if SEED_RE.search(name) is None:
        return [(name, cmd)]
    return [(SEED_RE.sub(f"_s{seed}", name), re.sub(r"--seed \d+", f"--seed {seed}", cmd)) for seed in seeds]


def rewrite_command(cmd, budget, out_dir):
    """The command with --budget and --out replaced; the run's folder is out_dir."""
    cmd = re.sub(r"--budget \S+", f"--budget {budget:.9f}", cmd)
    return re.sub(r"--out \S+", f"--out {out_dir}", cmd)


def command_budget(cmd):
    return float(re.search(r"--budget (\S+)", cmd).group(1))


DATASET_OF = {"spacev-aker-0.6": "spacev", "spacev-aker-0.99": "spacev", "medrag-ip-100k": "medrag",
              "triviaqa-ip-0.6": "triviaqa", "triviaqa-ip-0.99": "triviaqa", "rc-diffusiondb": "laion"}


def make_round(ns, run, sources, state, growth, seeds=(0, 1, 2), dataset_of=None):
    """Fill the namespace of a round's jobs.py.

    sources: source rounds whose ReCal jobs and post steps are rerun; state: job group (name without the seed suffix) ->
    complete state in bytes of the source runs; growth: margin share of the state (one number or a group -> share dict).
    Only the groups in state are rerun; prep steps of the sources stay. Seeds the source did not run use its job as template."""
    here = f"scripts/rounds/{run}"
    srcs = [load_source(r) for r in sources]
    dataset_of = dataset_of or DATASET_OF

    def share(group):
        return growth[group] if isinstance(growth, dict) else growth

    def mine(cell, budget, group):
        if not group.startswith(cell + "_"):
            return False
        m = re.search(r"_b([0-9.]+)$", group)
        return m is None or float(m.group(1)) == budget

    def cells(dataset):
        out = []
        for src in srcs:
            for key in src.cells(dataset):
                if key not in out and any(mine(key[0], key[1], g) for g in state):
                    out.append(key)
        return out

    def reduced(group, budget, dataset):
        return reduced_budget(budget, state[group], share(group), dataset, group)

    def jobs(dataset, cell, budget, threads):
        out = []
        for src in srcs:
            if (cell, budget) not in src.cells(dataset):
                continue
            for name, sets in (src.jobs(dataset, cell, budget, threads) if hasattr(src, "jobs") else []):
                group = group_of(name)
                if group not in state:
                    continue
                value = reduced(group, float(get_set(sets, "budget")), dataset)
                for new_name, new_sets in with_seeds(name, sets, seeds):
                    if new_name not in {n for n, _ in out}:
                        out.append((new_name, rewrite(new_sets, value, run, dataset, new_name)))
        return out

    def steps(dataset, cell, budget, threads):
        out = []
        for src in srcs:
            if (cell, budget) not in src.cells(dataset):
                continue
            for name, cmd, expect, rest in (src.post(dataset, cell, budget, threads) if hasattr(src, "post") else []):
                group = group_of(name)
                if name.endswith("_prep"):
                    out.append((name, cmd, expect, rest))
                elif group in state:
                    value = reduced(group, command_budget(cmd), dataset)
                    for new_name, new_cmd in with_seeds_step(name, cmd, seeds):
                        run_dir = common.RUNS / run / dataset / new_name
                        if new_name in {s[0] for s in out}:
                            continue
                        out.append((new_name, rewrite_command(new_cmd, value, run_dir), str(run_dir / "ogreedy.json"), rest))
        return out

    def run_names(dataset, cell, budget):
        return [n for n, _ in jobs(dataset, cell, budget, 1)] + [
            n for n, _, e, _ in steps(dataset, cell, budget, 1) if e.endswith("ogreedy.json")]

    def meta(dataset, cell, budget):
        return [(n, budget, state[group_of(n)] * (1 + share(group_of(n)))) for n in run_names(dataset, cell, budget)]

    def report_step(dataset, cell, budget):
        out = common.RUNS / run / dataset / f"{cell}_b{budget:g}_report" / "report.json"
        cmd = (f"{common.PY} scripts/rounds/state_rerun_report.py {run} --dataset {dataset} --cell {cell} "
               f"--budget {budget:g} --out {out}")
        return (f"{cell}_b{budget:g}_report", cmd, str(out), [])

    def post(dataset, cell, budget, threads):
        return steps(dataset, cell, budget, threads) + [report_step(dataset, cell, budget)]

    def expected(dataset, cell, budget):
        return [f"{n}/ogreedy.json" for n in run_names(dataset, cell, budget)] + [f"{cell}_b{budget:g}_report/report.json"]

    ns.update(RUN=run, STOP_ON_FAILURE=False, SEEDS=tuple(seeds), STATE=state, GROWTH=growth, SOURCES=tuple(sources),
              cells=cells, jobs=jobs, post=post, expected=expected, meta=meta)
