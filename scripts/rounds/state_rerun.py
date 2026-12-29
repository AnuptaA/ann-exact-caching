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


def reduced_budget(budget, state_bytes, growth, dataset):
    n_db, vec_bytes = GEOMETRY[dataset]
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
    n_db, vec_bytes = GEOMETRY[dataset]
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
