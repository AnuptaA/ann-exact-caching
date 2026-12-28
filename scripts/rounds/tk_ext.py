"""Continuation of the extended confirm for the eval-tk cells ("no setting meets the target").

A round runs a few batches of 3 full-stream runs per cell, in the cell's own ranked order, and stops at the first batch that holds
a pass (retention >= T - 0.01 and charge share of the budget <= 1.01). Runs that exist count as tried, so the next round resumes
where this one stopped. Each step writes report.json: settings listed, tried before, tried now, the best passing run among all
full-stream runs of the cell (stored ones included) or the exhausted list, and order.json with the order tried.

  python scripts/rounds/tk_ext.py qv --cell C --budget B --k K --target T --batches N --out DIR [--pool-from LABEL] [--dry]
  python scripts/rounds/tk_ext.py aker --cell C --budget B --mode aker|prox --target T --batches N --out DIR [--dry]

Report fields: settings_listed is the number of prefix runs of the cell (Aker and Proximity+: of the mode); settings_in_scope
(QVCache) and ranked (Aker and Proximity+) are the ones the round may confirm, those that meet the prefix floor, or all for a
QVCache cell without --ranked-only. Round jobs.py files call hooks()."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import common

CHARGE_LIMIT = 1.01
TOL = 0.01
PREFIX = 40000
WORKERS = 3
SIM = "simulations/approximate_hits"
DRY_RES = "dry_tkext"

QV = "qv"
AKER = "aker"
CELLS = {
    "triviaqa": [dict(kind=QV, cell="medrag-ip-100k", budget=0.001, k=100, T=0.9, pool_from="medrag", stage_medrag=True, skip_batches=17, batches=1)],
    "triviaqa2": [dict(kind=QV, cell="medrag-ip-100k", budget=0.001, k=100, T=0.9, pool_from="medrag", stage_medrag=True, skip_batches=19, batches=1)],
    "laion": [dict(kind=QV, cell="medrag-ip-100k", budget=0.001, k=100, T=0.9, pool_from="medrag", stage_medrag=True, first_setting="D0.3_m2_p0.5_r16x8", wait_driver=True, batches=3)],
    "medrag": [dict(kind=QV, cell="medrag-ip-100k", budget=0.001, k=100, T=0.9, first_setting="D0.3_m2_p0.9_r32x16_c5000", batches=1)],
}
BATCHES = {"triviaqa": 3, "triviaqa2": 3, "laion": 30, "medrag": 6}
DRY_BATCHES = {QV: 0, AKER: 1}
DRY_REAL_QV = {"medrag": 1}  # cells of this dataset whose first QVCache cell runs one real batch in a dry round


def label(c: dict) -> str:
    if c["kind"] == QV:
        return f"{c['cell']}_b{c['budget']:g}_k{c['k']}_T{c['T']:g}"
    return f"{c['cell']}_b{c['budget']:g}_{c['mode']}_T{c['T']:g}"


def step_command(dataset: str, c: dict, out: Path, batches: int, dry: bool) -> str:
    base = f"{common.PY} scripts/rounds/tk_ext.py {c['kind']} --cell {c['cell']} --budget {c['budget']:g} --target {c['T']:g}"
    base += f" --batches {batches} --out {out}" + (" --dry" if dry else "")
    if c["kind"] == QV:
        base += f" --k {c['k']}" + (f" --pool-from {c['pool_from']}" if c.get("pool_from") else "")
        base += " --ranked-only" if c.get("ranked_only") else ""
        base += f" --skip-batches {c['skip_batches']}" if c.get("skip_batches") else ""
        base += f" --first-setting {c['first_setting']}" if c.get("first_setting") else ""
        base += " --wait-driver" if c.get("wait_driver") else ""
        base += f" --stage-k {c['stage_k']}" if c.get("stage_k") else ""
        base += " --stage-medrag" if c.get("stage_medrag") else ""
    else:
        base += f" --mode {c['mode']}"
    return base


def hooks(run: str, dry: bool = False):
    """cells, jobs, post, expected of a round's jobs.py."""
    def key(dataset):
        return common.S3_LABEL or dataset

    def cells(dataset):
        return [("tk-ext", 0)] if key(dataset) in CELLS else []

    def jobs(dataset, cell, budget, threads):
        return []

    def post(dataset, cell, budget, threads):
        steps = []
        for i, c in enumerate(CELLS[key(dataset)]):
            out = common.RUNS / run / dataset / label(c)
            if dry:
                batches = DRY_REAL_QV.get(key(dataset), 0) if c["kind"] == QV and i == 0 else DRY_BATCHES[c["kind"]]
            else:
                batches = c.get("batches", BATCHES[key(dataset)])
            steps.append((label(c), step_command(dataset, c, out, batches, dry), str(out / "report.json"), []))
        return steps

    return cells, jobs, post, (lambda dataset, cell, budget: [])


def load(path) -> dict:
    return json.loads(Path(path).read_text())


def copy_pool(res_dir: Path, source: str, rel: str) -> int:
    """Copies the other instance's small run files of this cell (prefix runs, first_full_*, full_*) from the S3 copies. A file
    with a result stays; an args-only file is moved aside (.argsonly) when the copy has the result."""
    bucket = os.environ["RECAL_BUCKET"]
    src = f"s3://{bucket}/runs/final/t02-copy-baseline-runs/{source}/baseline_runs_copy/files/{rel}/runs/"
    tmp = res_dir.parent / f"{res_dir.name}_pool_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    subprocess.run(["aws", "s3", "cp", "--recursive", src, str(tmp), "--exclude", "*",
                    "--include", "full_*.json", "--include", "first_full_*.json", "--include", f"*_q{PREFIX}.json",
                    "--only-show-errors"], check=True)
    runs = res_dir / "runs"
    runs.mkdir(exist_ok=True)
    copied = 0
    for f in sorted(tmp.glob("*.json")):
        mine = runs / f.name
        if mine.exists():
            if "retention" in load(mine) or "retention" not in load(f):
                continue
            mine.rename(mine.with_name(f"{mine.name}.argsonly"))
        shutil.copy(f, mine)
        copied += 1
    shutil.rmtree(tmp)
    return copied


def finished_runs(runs: Path) -> dict:
    """Full-stream runs with a result (a copy may hold a file that only has its args), by setting."""
    found = {}
    for f in runs.glob("full_*.json"):
        run = load(f)
        if "retention" in run:
            found[f.stem[len("full_"):]] = run
    return found


def start_snapshot(store: Path, runs: Path, target: float) -> set:
    """Settings with a full run before the first continuation round of this target; written once. A pass among the others ends
    the cell."""
    path = store / f"tk_ext_start_T{target:g}.json"
    if not path.exists():
        path.write_text(json.dumps(sorted(finished_runs(runs))))
    return set(load(path))


def stage_store(store: Path, source: Path, label: str, rel: str, k: int) -> None:
    """Creates the store of a k whose answers are the same file as another k's (k 1 and 5 reuse the k 10 labels): cell.json from the
    other instance's S3 copy, top, stream and PCA sample from the source store. Nothing existing is touched."""
    if (store / "cell.json").exists():
        return
    bucket = os.environ["RECAL_BUCKET"]
    (store / "runs").mkdir(parents=True, exist_ok=True)
    src = f"s3://{bucket}/runs/final/t02-copy-baseline-runs/{label}/baseline_runs_copy/files/{rel}/cell.json"
    subprocess.run(["aws", "s3", "cp", src, str(store / "cell.json"), "--only-show-errors"], check=True)
    staged, mine = load(store / "cell.json"), load(source / "cell.json")
    differ = [key for key in set(staged) | set(mine) if key not in ("k", "top") and staged.get(key) != mine.get(key)]
    if staged.get("k") != k or differ:
        (store / "cell.json").rename(store / "cell.json.rejected")
        raise SystemExit(f"staged cell.json differs from the source store in {sorted(differ)} (k {staged.get('k')})")
    for name in ("top.npy", "stream.npy", "base_pca100k.bin"):
        if (source / name).exists():
            shutil.copy(source / name, store / name)


MEDRAG_DB_BYTES = 73482047360
MEDRAG_MIN_FREE = 90e9
MEDRAG_INPUTS = {
    "datasets/aker/medrag-ip-docs.npy": "inputs/medrag/medrag-ip-docs.npy",
    "{res}/online/medrag-ip-100k/meta.json": "inputs/micro/medrag/medrag/meta.json",
    "{res}/online/medrag-ip-100k/q.npy": "inputs/micro/medrag/medrag/q.npy",
    "{res}/online/medrag-ip-100k/streams.npz": "inputs/micro/medrag/medrag/streams.npz",
    "{res}/backends/medrag-ip-100k/diskann.npz": "inputs/final/medrag/diskann/backends/medrag-ip-100k/diskann.npz",
    "{res}/backends/medrag-ip-100k/diskann.json": "inputs/final/medrag/diskann/backends/medrag-ip-100k/diskann.json",
    "{res}/backends/medrag-ip-100k-k100/diskann.npz": "inputs/final/medrag/diskann/backends/medrag-ip-100k-k100/diskann.npz",
    "{res}/backends/medrag-ip-100k-k100/diskann.json": "inputs/final/medrag/diskann/backends/medrag-ip-100k-k100/diskann.json",
}


def s3_fetch(key: str, dest: Path) -> None:
    """Downloads s3://bucket/key to dest unless dest exists."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    subprocess.run(["aws", "s3", "cp", f"s3://{os.environ['RECAL_BUCKET']}/{key}", str(part), "--only-show-errors"], check=True)
    part.rename(dest)


def stage_medrag(res_dir: Path, cell: str, budget: float, k: int, label: str, rel: str) -> None:
    """Builds the MedRAG cell store of k on an instance that has no MedRAG data: base vectors, prep and DiskANN labels from the
    S3 inputs, cell.json by baseline_settings qv-cell, then checked against the cell.json of the S3 copy of the MedRAG instance."""
    if (res_dir / "cell.json").exists():
        return
    repo = common.REPO
    if shutil.disk_usage(repo).free < MEDRAG_MIN_FREE and not (repo / "datasets/aker/medrag-ip-docs.npy").exists():
        raise SystemExit(f"less than {MEDRAG_MIN_FREE / 1e9:.0f} GB free for the MedRAG base vectors")
    for dest, key in MEDRAG_INPUTS.items():
        if k != 100 and "k100" in dest:
            continue
        s3_fetch(key, repo / dest.format(res=common.RES))
    db = repo / "datasets/aker/medrag-ip-docs.npy"
    if db.stat().st_size != MEDRAG_DB_BYTES:
        raise SystemExit(f"{db} has {db.stat().st_size} bytes, expected {MEDRAG_DB_BYTES}")
    link = db.with_name("medrag-ip-docs-f32.npy")
    if not link.exists():
        link.symlink_to(db.name)
    subprocess.run([common.PY, "scripts/rounds/baseline_settings.py", "qv-cell", cell, f"{budget:g}", str(k)], cwd=repo, check=True,
                   env=dict(os.environ, PYTHONPATH=str(repo)))
    copy = res_dir / "cell_medrag_copy.json"
    subprocess.run(["aws", "s3", "cp", f"s3://{os.environ['RECAL_BUCKET']}/runs/final/t02-copy-baseline-runs/{label}/baseline_runs_copy/"
                    f"files/{rel}/cell.json", str(copy), "--only-show-errors"], check=True)
    built, theirs = load(res_dir / "cell.json"), load(copy)
    differ = sorted(key for key in set(built) | set(theirs) if built.get(key) != theirs.get(key))
    if differ:
        (res_dir / "cell.json").rename(res_dir / "cell.json.rejected")
        raise SystemExit(f"built cell.json differs from the MedRAG instance's in {differ}")


def run_verify(a) -> int:
    """Re-runs one stored full run of the store and compares hit rate and retention (runs are deterministic)."""
    sys.path.insert(0, str(common.REPO / SIM))
    import qv_det_final as qf
    b = f"{a.budget:g}"
    runs = qf.runs_dir(a.cell, b)
    marker = runs.parent / "tk_ext_verified.json"
    if marker.exists():
        return 0
    stored = finished_runs(runs)
    if not stored:
        raise SystemExit("no stored full run to verify against")
    tag = sorted(stored)[0]
    qf._run(a.cell, b, f"verify_{tag}", qf.extra_of(stored[tag]["args"]))
    got = load(runs / f"verify_{tag}.json")
    same = {key: got[key] == stored[tag][key] for key in ("hit_rate", "retention")}
    result = dict(setting=tag, stored={key: stored[tag][key] for key in same}, rerun={key: got[key] for key in same}, same=same)
    print(json.dumps(result), flush=True)
    if not all(same.values()):
        return 1
    marker.write_text(json.dumps(result, indent=1))
    return 0


def seed_dry_store(src: Path, dst: Path) -> None:
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("timed_*", "*.log", "*.perq*"))


def wait_for_driver(cell: str, poll_seconds: int = 60, max_hours: float = 8) -> None:
    """Waits until no qv_det_final process of the cell is running (a driver started outside the rounds)."""
    deadline = time.time() + max_hours * 3600
    while subprocess.run(["pgrep", "-f", f"qv_det_final.py {cell}"], capture_output=True).returncode == 0:
        if time.time() > deadline:
            raise SystemExit(f"a qv_det_final run of {cell} is still running after {max_hours:g} h")
        time.sleep(poll_seconds)


def run_qv(a) -> dict:
    import baseline_settings as bs
    if a.wait_driver:
        wait_for_driver(a.cell)
    res = bs.qv_res(a.k)
    cell_rel = f"{a.cell}/b{a.budget:g}"
    store = common.REPO / common.RES / res / cell_rel
    if a.stage_medrag:
        rel_src = f"{bs.qv_res(a.k)}/{cell_rel}"
        stage_medrag(store, a.cell, a.budget, a.k, a.pool_from, rel_src)
        copy_pool(store, a.pool_from, rel_src)
        env_real = bs.qv_env(a.k, bs.QV_TUNE_CPUSET)
        verified = subprocess.run(f"{env_real} {common.PY} scripts/rounds/tk_ext.py verify --cell {a.cell} --budget {a.budget:g} "
                                  f"--target {a.target:g} --batches 0 --out {a.out}", shell=True, cwd=common.REPO,
                                  env=dict(os.environ, PYTHONPATH=str(common.REPO))).returncode
        if verified != 0:
            raise SystemExit("the staged store does not reproduce a stored full run")
    if a.stage_k:
        stage_store(store, common.REPO / common.RES / bs.qv_res(a.stage_k) / cell_rel, a.pool_from, f"{res}/{cell_rel}", a.k)
    if a.dry:
        res = f"{res}_{DRY_RES}"
        seed_dry_store(store, common.REPO / common.RES / res / cell_rel)
        store = common.REPO / common.RES / res / cell_rel
    runs = store / "runs"
    env = bs.qv_env(a.k, bs.QV_TUNE_CPUSET).replace(f"QV_RES={bs.qv_res(a.k)}", f"QV_RES={res}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    copied = copy_pool(store, a.pool_from, f"{bs.qv_res(a.k)}/{cell_rel}") if a.pool_from else 0
    cell = f"{a.cell}:{a.budget:g}"
    flags = f"--target {a.target:g} --tol {TOL:g} --prefix _q{PREFIX}"
    order_file = out / "candidates.json"
    subprocess.run(f"{env} {common.PY} {SIM}/qv_det_final.py {cell} --list-out {order_file} {flags}", shell=True, cwd=common.REPO,
                   check=True)
    candidates = load(order_file)["cells"][cell]
    start = start_snapshot(store, runs, a.target)
    before = finished_runs(runs)
    sys.path.insert(0, str(common.REPO / SIM))
    os.environ["QV_RES"] = res
    import qv_det_final as qf
    floor = a.target - TOL

    def passing_runs(found: dict) -> list:
        out_list = []
        for tag, run in sorted(found.items()):
            share = qf.charge_share(a.cell, f"{a.budget:g}", run)
            if run["retention"] >= floor and share <= CHARGE_LIMIT:
                out_list.append(dict(setting=tag, hit_rate=run["hit_rate"], recall=run["retention"], charge_share=share))
        return out_list

    found_earlier = [p for p in passing_runs(before) if p["setting"] not in start]
    suffix = f"_{out.parent.parent.name[:4]}"
    started = time.time()
    rc = 0
    skip = f"--skip-batches {a.skip_batches} " if a.skip_batches else ""
    skip += f"--first-setting {a.first_setting} " if a.first_setting else ""
    if not found_earlier:
        rc = subprocess.run(
            f"{env} {common.PY} {SIM}/qv_det_final.py {cell} --workers 8 --until-floor --max-confirm 1000 --new-runs-only "
            f"{'--ranked-only ' if a.ranked_only else ''}--pool-full --max-batches {a.batches} {skip}--charge-limit {CHARGE_LIMIT:g} --out-suffix {suffix} {flags}",
            shell=True, cwd=common.REPO).returncode
    seconds = time.time() - started
    tried_file = store / f"ext_tried{suffix}.json"
    if tried_file.exists():
        shutil.copy(tried_file, out / "order.json")
    after = finished_runs(runs)
    passing = passing_runs(after)
    infeasible_file = store / "infeasible_configs.json"
    infeasible = {x["setting"] for x in load(infeasible_file)} if infeasible_file.exists() else set()
    listed = [c["setting"] for c in candidates]
    scope = [c["setting"] for c in candidates if c["meets_prefix_floor"] or not a.ranked_only]
    usable = [t for t in scope if t not in infeasible]
    best = max(passing, key=lambda p: p["hit_rate"]) if passing else None
    remaining = [t for t in usable if t not in after]
    return dict(cell=a.cell, budget=a.budget, k=a.k, target=a.target, floor=floor, charge_limit=CHARGE_LIMIT,
                settings_listed=len(listed), settings_in_scope=len(scope), meet_prefix_floor=sum(c["meets_prefix_floor"] for c in candidates),
                infeasible=len(infeasible & set(listed)), tried_before=len([t for t in usable if t in before]),
                tried_now=len([t for t in usable if t in after and t not in before]), remaining=len(remaining),
                full_runs_total=len(after), pool_files_copied=copied, best_passing=best, passing_runs=len(passing),
                pass_found_by_continuation=bool([p for p in passing if p["setting"] not in start]),
                exhausted=best is None and not remaining, batches_cap=a.batches, seconds=seconds, rc=rc)


def aker_geometry(cell: str, budget: float) -> tuple:
    import baseline_settings as bs
    n_db, d, coord = bs.cell_geometry(cell)
    return d, coord, int(budget * n_db * d * coord)


def aker_options(cell: str, budget: float, mode: str, floor: float, batches: int, geometry: tuple, backend_file: str) -> str:
    """Arguments of aker_tune.py for one confirm step."""
    return (f"{cell}:{budget:g} --workers {WORKERS} --no-pin --target {floor:g} --k 10 --confirm-until-floor "
            f"--confirm-mode {mode} --max-batches {batches} --charge-limit {CHARGE_LIMIT:g} "
            f"--geometry {','.join(str(x) for x in geometry)} --backend-file {backend_file} --backend-target 0.95")


def run_aker(a) -> dict:
    import baseline_settings as bs
    sys.path.insert(0, str(common.REPO / SIM))
    sys.path.insert(0, str(common.REPO / SIM / "aker_real"))
    import aker_bytes
    import aker_series

    tune_dir = common.REPO / bs.aker_tune_dir(10)
    cell_rel = f"{a.cell}"
    folder = tune_dir / cell_rel / f"trace_b{a.budget:g}"
    if a.dry:
        dry_dir = tune_dir.with_name(f"{tune_dir.name}_{DRY_RES}")
        for sub in (f"trace_b{a.budget:g}", f"trace_b{a.budget:g}_pre"):
            shutil.rmtree(dry_dir / cell_rel / sub, ignore_errors=True)
            shutil.copytree(folder.parent / sub, dry_dir / cell_rel / sub, ignore=shutil.ignore_patterns("logs"))
        tune_dir, folder = dry_dir, dry_dir / cell_rel / f"trace_b{a.budget:g}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d, coord, budget_bytes = aker_geometry(a.cell, a.budget)
    floor = a.target - TOL
    pool_frac = (folder / "POOL_FRAC").read_text().strip()
    env = (f"RECAL_REPO={common.REPO} RECAL_PY={common.PY} AKER_TUNE_OUT={tune_dir} AKER_POOL_FRAC={pool_frac} "
           f"AKER_PREFIX_REQ={bs.AKER_PREFIX} ")
    cmd = (f"{env}{common.PY} {SIM}/aker_real/aker_tune.py "
           + aker_options(a.cell, a.budget, a.mode, floor, a.batches, (d, coord, budget_bytes), bs.backend_file(a.cell, 10)))

    def mode_runs(path: Path) -> dict:
        found = {}
        for f in path.glob("*.json"):
            sx = aker_series.split(f.stem)
            if sx and aker_series.parse(sx[0])["mode"] == a.mode:
                found[f.stem] = f
        return found

    before = set(mode_runs(folder))
    started = time.time()
    rc = subprocess.run(cmd, shell=True, cwd=common.REPO).returncode
    seconds = time.time() - started
    confirm_file = folder / ("CONFIRM.json" if a.mode == "aker" else f"CONFIRM_{a.mode}.json")
    confirm = load(confirm_file) if confirm_file.exists() else {}
    if confirm:
        shutil.copy(confirm_file, out / "order.json")
    passing = []
    for stem, f in sorted(mode_runs(folder).items()):
        run = load(f)
        ret = run["summary"]["retention_vs_backend"]
        used = aker_bytes.bytes_of(aker_bytes.parse_status(run["status"]), d, coord, 10, a.mode == "aker")
        if ret >= floor and used / budget_bytes <= CHARGE_LIMIT:
            passing.append(dict(setting=stem, hit_rate=run["summary"]["hit_rate"], recall=ret, charge_share=used / budget_bytes))
    best = max(passing, key=lambda p: p["hit_rate"]) if passing else None
    after = set(mode_runs(folder))
    return dict(cell=a.cell, budget=a.budget, mode=a.mode, target=a.target, floor=floor, charge_limit=CHARGE_LIMIT,
                settings_listed=len(mode_runs(folder.parent / f"{folder.name}_pre")), ranked=confirm.get("ranked"),
                tried_before=(confirm.get("tried", 0) - confirm.get("new_runs", 0)) if confirm else None,
                tried_now=confirm.get("new_runs"), remaining=confirm.get("remaining"), full_runs_total=len(after),
                new_full_files=len(after - before), best_passing=best, passing_runs=len(passing),
                exhausted=best is None and confirm.get("remaining") == 0, batches_cap=a.batches, seconds=seconds, rc=rc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=(QV, AKER, "verify"))
    ap.add_argument("--cell", required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--target", type=float, required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--mode", default="aker")
    ap.add_argument("--batches", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool-from")
    ap.add_argument("--ranked-only", action="store_true")
    ap.add_argument("--skip-batches", type=int, default=0)
    ap.add_argument("--first-setting")
    ap.add_argument("--wait-driver", action="store_true", help="wait until no other qv_det_final run of this cell is running")
    ap.add_argument("--stage-medrag", action="store_true", help="fetch the MedRAG inputs from S3 and build the cell store here")
    ap.add_argument("--stage-k", type=int, help="create this cell's store from the one of this k when it has none")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.kind == "verify":
        return run_verify(a)
    report = run_qv(a) if a.kind == QV else run_aker(a)
    (Path(a.out) / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)
    return 0 if report["rc"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
