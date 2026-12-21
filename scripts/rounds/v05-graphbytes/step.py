"""One step of v05-graphbytes: the r09 job of a SPACEV cell (seed 0) run with the code of one commit.

  step.py --label LABEL --rev REV --cell CELL --out DIR [--oldcore SHA]

REV is a commit or `head` (the repo itself). Other commits get a worktree under RECAL_WT (default /data/wt) whose results entries
link to the repo's, so every step reads the same prep, backend and tuning files. The cache core is rebuilt whenever the hash of
cachecore.cpp differs from the one it was built from. --oldcore SHA builds that commit's cachecore.cpp under the REV code in a worktree of its own (the repo is not touched).
Writes DIR/step.json (p, cached vectors, entries, hit rate, recall, charged graph bytes per element), only when the run passed."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CORE_DIR = "simulations/approximate_hits/cachecore"
RESULTS = "simulations/approximate_hits/results"
LINKED = (RESULTS, "datasets")
R = 100
SNIPPET = """
import importlib.util, sys
sys.path.insert(0, "scripts/rounds")
import common
spec = importlib.util.spec_from_file_location("r09", "scripts/rounds/r09-diskannpq/jobs.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
cell, out = sys.argv[1], sys.argv[2]
for name, sets in mod.jobs("spacev", cell, 0.01, 8):
    if name == f"{cell}_R100_pq_s0":
        print(common.run_command([("out=" + out) if s.startswith("out=") else s for s in sets]))
        break
else:
    sys.exit(f"no job {cell}_R100_pq_s0")
"""


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def core_hash(tree):
    return hashlib.sha256((tree / CORE_DIR / "cachecore.cpp").read_bytes()).hexdigest()


def worktree(repo, rev, name):
    if rev == "head":
        return repo
    tree = Path(os.environ.get("RECAL_WT", "/data/wt")) / name
    if not tree.exists():
        subprocess.run(["git", "-C", str(repo), "fetch", "-q", "origin"], check=False)
        tree.parent.mkdir(parents=True, exist_ok=True)
        git(repo, "worktree", "add", "--detach", str(tree), rev)
    link_results(repo, tree)
    return tree


def link_results(repo, tree):
    """Links every entry of the repo's untracked data folders (results, datasets) that the worktree lacks. The folders exist in a
    worktree (they hold tracked files), so linking each folder as a whole would never happen."""
    for rel in LINKED:
        source, target = (repo / rel).resolve(), tree / rel
        if not source.exists():
            continue
        target.mkdir(parents=True, exist_ok=True)
        for entry in source.iterdir():
            if not (target / entry.name).exists():
                (target / entry.name).symlink_to(entry)


def build_core(tree, py):
    """Rebuilds _cachecore when the source hash differs from the stamp of the last build; returns the hash."""
    want = core_hash(tree)
    stamp = tree / CORE_DIR / ".built_from"
    built = list((tree / CORE_DIR).glob("_cachecore*.so"))
    if not built or not stamp.exists() or stamp.read_text().strip() != want:
        for old in built:
            old.unlink()
        subprocess.run(["sh", str(tree / CORE_DIR / "build.sh")], check=True, env=dict(os.environ, PY=py))
        stamp.write_text(want + "\n")
    return want


def summarize(ogreedy):
    r = json.loads(Path(ogreedy).read_text())
    args, log = r["args"], r["log"]
    warm = args.get("warmup") or 0
    post = [b for b in log if b["t"] > warm] or log
    served = sum(b["served"] for b in post)
    late = log[len(log) // 2:]
    last = log[-1]
    charged = last["charged_bytes"]
    return {
        "p": float(np.mean([b["p"] for b in late])),
        "cached": int(last["cached"]),
        "entries": int(last["entries"]),
        "hit": served / max(sum(b["n"] for b in post), 1),
        "recall_labels": sum(b["served_retention_sum"] for b in post) / max(served, 1),
        "recall_exact": sum(b["served_retention_exact_sum"] for b in post) / max(served, 1),
        "graph_b_per_element": charged["graph"] / max(last["cached"], 1),
        "center_graph_b_per_element": charged["center_graph"] / max(last["entries"], 1),
        "samples_mb": charged["samples"] / 1e6,
        "memory": last.get("memory"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--rev", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--oldcore")
    ap.add_argument("--timeout", type=int, default=2400)
    a = ap.parse_args()
    repo = Path(os.environ.get("RECAL_REPO", "/data/thesis"))
    py = os.path.abspath(repo / os.environ.get("RECAL_PY", ".venv-core/bin/python"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.oldcore:
        # never touch the repo's own source or compiled core: the old core is built in a worktree of its own
        tree = worktree(repo, git(repo, "rev-parse", "HEAD"), f"head_oldcore_{a.oldcore}")
        git(tree, "checkout", a.oldcore, "--", f"{CORE_DIR}/cachecore.cpp")
    else:
        tree = worktree(repo, a.rev, a.label.rsplit("_", 1)[0] if a.rev != "head" else "head")
    chash = build_core(tree, py)
    sha = git(tree, "rev-parse", "HEAD")
    print(f"{a.label}: code {sha} core source {chash}" + (f" (cachecore.cpp of {a.oldcore})" if a.oldcore else ""), flush=True)
    env = dict(os.environ, RECAL_REPO=str(tree), RECAL_RUNS=str(out), PYTHONPATH=str(tree))
    run_dir = out / "run"
    cmd = subprocess.run([py, "-c", SNIPPET, a.cell, str(run_dir)], cwd=tree, env=env, capture_output=True, text=True)
    if cmd.returncode:
        sys.exit(cmd.stderr)
    t0 = time.time()
    with open(out / "run.log", "w") as log:
        rc = subprocess.run(cmd.stdout.strip(), shell=True, cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT,
                            timeout=a.timeout).returncode
    seconds = round(time.time() - t0, 1)
    meta = {"label": a.label, "rev": a.rev, "code": sha, "oldcore": a.oldcore, "core_hash": chash, "cell": a.cell,
            "command": cmd.stdout.strip(), "returncode": rc, "seconds": seconds}
    if rc:
        (out / "failed.json").write_text(json.dumps(meta, indent=1))
        sys.exit(f"{a.label}: run failed rc {rc}")
    meta.update(summarize(run_dir / "ogreedy.json"))
    (out / "step.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("p", "cached", "entries", "hit", "recall_labels", "graph_b_per_element")}))


if __name__ == "__main__":
    main()
