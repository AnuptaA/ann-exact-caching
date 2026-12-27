"""Aker, Proximity+ and QVCache untimed in front of LanceDB: hits are scored against LanceDB's answers.

  python scripts/rounds/lance_baselines.py aker --cell C --budget B --out DIR
  python scripts/rounds/lance_baselines.py qv --cell C --budget B --out DIR
  python scripts/rounds/lance_baselines.py timed-new --cell C --budget B --out DIR
  python scripts/rounds/lance_baselines.py preflight --cell C --budget B --out DIR

aker and qv first run the stored setting (the DiskANN pick) with LanceDB's answers as labels. When its recall of hits is below
the floor (T - 0.01) or its charge is above 1.01 x the budget, the ranked settings of the DiskANN tuning follow in batches, until
a batch holds a passing run; the best passing run within the charge limit is the result. timed-new times, on DiskANN labels as
the other timed runs, every selected setting that differs from the stored one (cache-path time does not depend on the backend).
Each step writes DIR/result.json.

Environment: RECAL_BUCKET (QVCache stores are read from the t02 copy of the tuning stores), LB_TAG (dry runs: suffix of the
working folders), LB_MAX_QUERIES (dry runs: short stream), LB_FLOOR (dry runs: another floor), LB_MAX_BATCHES (dry runs: cap on the
continuation), LB_FORCE_TIMED=1 (dry runs: time the selected settings even when they equal the stored ones).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import baseline_settings as bs
import common

REPO = common.REPO
RES = Path(common.RES)
FLOOR = round(float(os.environ.get("LB_FLOOR", bs.T0 - bs.AKER_TOL)), 6)
CHARGE_LIMIT = 1.01
BATCH = 8
QV_BATCH = 3
MAX_QUERIES = int(os.environ.get("LB_MAX_QUERIES", 0)) or None
MAX_BATCHES = int(os.environ.get("LB_MAX_BATCHES", 0)) or None
FORCE_TIMED = os.environ.get("LB_FORCE_TIMED") == "1"
TAG = os.environ.get("LB_TAG", "")
COPY = "runs/final/t02-copy-baseline-runs/{label}/baseline_runs_copy/files"
PREFIX = "_q40000"

# Tag of the Aker tuning folders of the stored pick (pbc7b reran this cell with a smaller pool).
AKER_TAG = {("spacev-aker-0.6", 0.1): "_pbc7r1"}

# (copy label, store folder, stored setting) of the QVCache pick of each cell.
QV_PICK = {
    ("spacev-aker-0.6", 0.01): ("spacev", "qvcache_det_diskann_pbcc2", "D0.05_m2_p0.9_r16x8_c5000_L256"),
    ("spacev-aker-0.6", 0.1): ("spacev", "qvcache_det_diskann_pbcc2", "D0.05_m2_p0.9_r16x8_c20000"),
    ("spacev-aker-0.99", 0.01): ("spacev", "qvcache_det_diskann_pbcc2", "D0.075_m2_p0.9_r16x8_c5000_SEQUENTIAL_ALL"),
    ("spacev-aker-0.99", 0.1): ("spacev", "qvcache_det_diskann_pbcc2", "D0.5_m2_p0.5_r16x8_SEQUENTIAL_ALL"),
    ("triviaqa-ip-0.6", 0.01): ("triviaqa2", "qvcache_det_diskann", "D0.005_m2_p0.9_r32x16_c20000_SEQUENTIAL_ALL"),
    ("triviaqa-ip-0.6", 0.1): ("medrag", "qvcache_det_diskann", "D0.05_m2_p0.5_r32x8_L512"),
    ("triviaqa-ip-0.99", 0.01): ("laion", "qvcache_det_diskann", "D0.0025_m2_p0.9_r32x16_SEQUENTIAL_ALL"),
    ("triviaqa-ip-0.99", 0.1): ("medrag", "qvcache_det_diskann", "D0.05_m2_p0.5_r32x8_L256"),
    ("rc-diffusiondb", 0.01): ("laion", "qvcache_det_diskann", "D0.005_m2_p0.9_r32x16_SEQUENTIAL_ALL"),
    ("rc-diffusiondb", 0.1): ("laion", "qvcache_det_diskann", "D0.05_m2_p0.5_r32x8_L256"),
    ("medrag-ip-100k", 0.001): ("medrag", "qvcache_det_diskann", "D0_m2_p0.5_r16x32_SEQUENTIAL_ALL"),
    ("medrag-ip-100k", 0.003): ("medrag", "qvcache_det_diskann", "D0.05_m2_p0.5_r32x8_SEQUENTIAL_ALL"),
}


def lance_file(cell: str) -> str:
    return f"{common.RES}/backends/{cell}-lance/lance.npz"


def log_stats(aker_json: Path) -> dict:
    log = json.loads(aker_json.read_text())["log"]
    n = sum(e["n"] for e in log)
    served = sum(e["served"] for e in log)
    retention = sum(e["served_retention_sum"] for e in log)
    return dict(n=n, hit=served / n, recall_of_hits=retention / served if served else 0.0)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


def eligible(run: dict) -> bool:
    return run["recall_of_hits"] >= FLOOR and run["charge_ratio"] <= CHARGE_LIMIT


def aker_run(mode: str, cell: str, budget: float, series: str, x: float, out: Path) -> dict:
    """One untimed run at a setting, scored against LanceDB's answers."""
    out.mkdir(parents=True, exist_ok=True)
    done = out / "run.json"
    if done.exists():
        return json.loads(done.read_text())
    rc = bs.timed_aker(mode, cell, budget, bs.T0, 10, out, timed=False, max_queries=MAX_QUERIES,
                       backend_labels=lance_file(cell), tuned_override=dict(series=series, x=x))
    if rc != 0:
        raise SystemExit(f"{mode} {series} {x:g} failed with rc {rc}")
    check = json.loads((out / "bytes_check.json").read_text())
    run = dict(series=series, x=x, charge_ratio=check["ratio"], **log_stats(out / "aker.json"))
    write_json(done, run)
    return run


def aker_ranking(cell: str, budget: float, mode: str, pick: tuple) -> list:
    """(series, x) of the DiskANN tuning's prefix runs of the mode that meet the target, best prefix hit rate first, pick left out."""
    folder = REPO / bs.aker_tune_dir(10) / cell / f"trace_b{budget:g}_pre"
    runs = []
    for f in sorted(folder.glob("*.json")):
        sx = bs.aker_series.split(f.stem)
        if sx is None or bs.aker_series.parse(sx[0])["mode"] != mode:
            continue
        s = json.loads(f.read_text())["summary"]
        if s["retention_vs_backend"] >= bs.T0 - bs.AKER_TOL:
            runs.append((sx[0], sx[1], s["hit_rate"]))
    runs.sort(key=lambda r: -r[2])
    return [(s, x) for s, x, _ in runs if (s, x) != pick]


def aker_mode(cell: str, budget: float, mode: str, out: Path) -> dict:
    tuned = json.loads((REPO / bs.tuned_path("aker", cell, budget)).read_text())[mode]
    pick = (tuned["series"], tuned["x"])
    tried = [aker_run(mode, cell, budget, *pick, out / f"{pick[0]}_{pick[1]:g}")]
    queue = aker_ranking(cell, budget, mode, pick)
    batches = 0
    while not any(eligible(r) for r in tried) and queue and (MAX_BATCHES is None or batches < MAX_BATCHES):
        batch, queue = queue[:BATCH], queue[BATCH:]
        with ThreadPoolExecutor(len(batch)) as pool:
            tried += list(pool.map(lambda sx: aker_run(mode, cell, budget, *sx, out / f"{sx[0]}_{sx[1]:g}"), batch))
        batches += 1
    passing = [r for r in tried if eligible(r)]
    best = max(passing, key=lambda r: r["hit"]) if passing else None
    return dict(mode=mode, stored=dict(series=pick[0], x=pick[1], diskann_hit=tuned["hit"], diskann_recall=tuned["ret"]),
                selected=best, passed=best is not None, changed=best is not None and (best["series"], best["x"]) != pick,
                batches=batches, ranked_left=len(queue), tried=tried)


def run_aker(a) -> None:
    tag = AKER_TAG.get((a.cell, a.budget))
    if tag:
        os.environ["RECAL_AKER_TAG"] = tag
    out = Path(a.out)
    modes = {}
    with ThreadPoolExecutor(2) as pool:
        futures = {m: pool.submit(aker_mode, a.cell, a.budget, m, out / m) for m in ("aker", "prox")}
        for m, f in futures.items():
            modes[m] = f.result()
    write_json(out / "result.json", dict(cell=a.cell, budget=a.budget, floor=FLOOR, aker_tag=tag or "", modes=modes))
    print(json.dumps({m: r["selected"] for m, r in modes.items()}), flush=True)


def s3_copy_root(label: str) -> str:
    return f"s3://{os.environ['RECAL_BUCKET']}/{COPY.format(label=label)}"


def seed_store(label: str, store: str, cell: str, budget: float, dst: Path) -> None:
    """Prefix runs, cell.json and region counts of a cell folder of the t02 copy (no full-stream runs, no final files)."""
    src = f"{s3_copy_root(label)}/{store}/{cell}/b{budget:g}/"
    dst.mkdir(parents=True, exist_ok=True)
    includes = ["--include", f"runs/*{PREFIX}.json", "--include", "cell.json", "--include", "region_counts.json",
                "--include", "infeasible*.json"]
    subprocess.run(["aws", "s3", "sync", src, str(dst), "--exclude", "*", *includes, "--only-show-errors"], check=True)


def fetch_pick_args(label: str, store: str, cell: str, budget: float, tag: str, pick_dir: Path) -> dict:
    """Arguments (sized as in the DiskANN tuning) of the stored setting's full-stream run."""
    target = pick_dir / f"full_{tag}.json"
    if not target.exists():
        src = f"{s3_copy_root(label)}/{store}/{cell}/b{budget:g}/runs/full_{tag}.json"
        subprocess.run(["aws", "s3", "cp", src, str(target), "--only-show-errors"], check=True)
    return json.loads(target.read_text())["args"]


def qv_dir(cell: str, budget: float, name: str) -> Path:
    return RES / f"{name}{TAG}" / cell / f"b{budget:g}"


def write_cell(cell: str, dst: Path, top: np.ndarray) -> None:
    """cell.json of the copy with the given answers as top and the stream of the cell's prep."""
    prep = RES / "online" / cell
    stream = np.load(prep / "streams.npz")["trace"]
    if MAX_QUERIES:
        stream = stream[:MAX_QUERIES]
    config = json.loads((dst / "cell.json").read_text())
    np.save(dst / "top.npy", top)
    np.save(dst / "stream.npy", stream)
    config.update(top="/out/top.npy", stream="/out/stream.npy", warmup=min(20000, len(stream) // 5))
    write_json(dst / "cell.json", config)


def qv_charge_share(cell: str, budget: float, final: dict, config: dict) -> float:
    sys.path.insert(0, str(REPO / "simulations" / "approximate_hits"))
    import qv_bytes
    args = json.loads((qv_dir(cell, budget, "qvcache_det_lance") / "runs" / f"full_{final['setting']}.json").read_text())["args"]
    regions = final.get("regions_measured") or final.get("regions_charged") or 0
    points = final["capacity"] * qv_bytes.point_bytes(config["dim"], config["native_coord_bytes"])
    return (points + qv_bytes.fixed_bytes(config["dim"], args["pca_dim"], regions)) / config["budget_bytes"]


def qv_environment(res_name: str, cpuset: str) -> dict:
    return dict(QV_DIR=str(bs.QV_DIR), QV_RES=res_name, QV_PCA_SAMPLE_RATE="10", QV_CPUSET=cpuset)


def run_pick(cell: str, budget: float, tag: str, args: dict) -> None:
    """Full-stream run of the stored setting on the LanceDB-labelled cell (qv_det_final's confirm: resizes when the region count
    outgrows the charge)."""
    sys.path.insert(0, str(REPO / "simulations" / "approximate_hits"))
    import qv_det_final
    qv_det_final.TARGET = FLOOR
    qv_det_final.confirm({(cell, f"{budget:g}"): [(tag, args)]}, 1)


def select_pick(cell: str, budget: float, tag: str, args: dict, dst: Path) -> None:
    """The stored setting passes: it is the result, no continuation."""
    import qv_det_final
    qv_det_final.TARGET = FLOOR
    qv_det_final.select({(cell, f"{budget:g}"): [(tag, args)]}, "final_lance.json")
    write_json(dst / "ext_tried_lance.json", dict(settings_tried=1, passed=True, stopped_at_deadline=False, settings=[tag]))


def run_qv(a) -> None:
    label, store, pick_tag = QV_PICK[(a.cell, a.budget)]
    dst = qv_dir(a.cell, a.budget, "qvcache_det_lance")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pick_args = fetch_pick_args(label, store, a.cell, a.budget, pick_tag, out / "pick_source")
    seed_store(label, store, a.cell, a.budget, dst)
    write_cell(a.cell, dst, np.load(lance_file(a.cell))["answer_0.95"])
    env = qv_environment(f"qvcache_det_lance{TAG}", bs.QV_TUNE_CPUSET)
    os.environ.update(env)
    run_pick(a.cell, a.budget, pick_tag, pick_args)
    pick_run = json.loads((dst / "runs" / f"full_{pick_tag}.json").read_text())
    if pick_run["retention"] >= FLOOR:
        select_pick(a.cell, a.budget, pick_tag, pick_args, dst)
    else:
        cmd = [common.PY, "simulations/approximate_hits/qv_det_final.py", f"{a.cell}:{a.budget:g}", "--workers", str(QV_BATCH),
               "--target", "0.9", "--tol", f"{0.9 - FLOOR:g}", "--until-floor", "--top", str(QV_BATCH), "--max-confirm",
               str(QV_BATCH * MAX_BATCHES if MAX_BATCHES else 1000), "--out-suffix", "_lance", "--prefix", PREFIX]
        subprocess.run(cmd, cwd=REPO, env=dict(os.environ, **env), check=True)
    final = json.loads((dst / "final_lance.json").read_text())
    tried = json.loads((dst / "ext_tried_lance.json").read_text())
    config = json.loads((dst / "cell.json").read_text())
    selected = dict(setting=final["setting"], hit=final["hit_mean"], recall_of_hits=final["retention_mean"],
                    meets=final["meets_target_fresh"], regions_within_charge=final["regions_within_charge"],
                    charge_ratio=qv_charge_share(a.cell, a.budget, final, config))
    result = dict(cell=a.cell, budget=a.budget, floor=FLOOR,
                  stored=dict(setting=pick_tag, lance_hit=pick_run["hit_rate"], lance_recall=pick_run["retention"]),
                  selected=selected, passed=bool(selected["meets"]),
                  changed=bool(selected["meets"]) and final["setting"] != pick_tag, tried=tried)
    write_json(out / "result.json", result)
    shutil.copy(dst / "final_lance.json", out / "final_lance.json")
    print(json.dumps(selected), flush=True)


def run_timed_new(a) -> None:
    """Timed runs (DiskANN labels, the usual way) of the settings the two untimed steps changed. Nothing to do: result.json says so."""
    aker_result = json.loads((Path(a.aker_dir) / "result.json").read_text())
    qv_result = json.loads((Path(a.qv_dir) / "result.json").read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = AKER_TAG.get((a.cell, a.budget))
    if tag:
        os.environ["RECAL_AKER_TAG"] = tag
    timed = {}
    for mode, res in aker_result["modes"].items():
        sel = res["selected"] or dict(series=res["stored"]["series"], x=res["stored"]["x"])
        if res["changed"] or FORCE_TIMED:
            rc = bs.timed_aker(mode, a.cell, a.budget, bs.T0, 10, out / mode, max_queries=MAX_QUERIES,
                               tuned_override=dict(series=sel["series"], x=sel["x"]))
            if rc != 0:
                raise SystemExit(f"timed {mode} failed with rc {rc}")
            data = json.loads((out / mode / "aker.json").read_text())
            timed[mode] = dict(series=sel["series"], x=sel["x"], cache_path_ms=float(np.mean(data["timing"]["dt_ms"])),
                               timed_hit=float(np.mean(data["timing"]["hit"])))
    if qv_result["changed"] or FORCE_TIMED:
        timed["qvcache"] = qv_timed(a, qv_result, out)
    write_json(out / "result.json", dict(cell=a.cell, budget=a.budget, timed=timed))
    print(json.dumps(timed), flush=True)


def qv_timed(a, qv_result: dict, out: Path) -> dict:
    """The selected QVCache setting timed once on a copy of the cell with DiskANN's answers."""
    label, store, pick_tag = QV_PICK[(a.cell, a.budget)]
    tag = qv_result["selected"]["setting"] if qv_result["passed"] else qv_result["stored"]["setting"]
    lance = qv_dir(a.cell, a.budget, "qvcache_det_lance")
    dst = qv_dir(a.cell, a.budget, "qvcache_det_lance_timed")
    seed_store(label, store, a.cell, a.budget, dst)
    (dst / "runs").mkdir(parents=True, exist_ok=True)
    shutil.copy(lance / "runs" / f"full_{tag}.json", dst / "runs" / f"full_{tag}.json")
    write_cell(a.cell, dst, np.load(bs.backend_file(a.cell, 10))["answer_0.95"])
    write_json(dst / "final.json", dict(setting=tag))
    env = dict(os.environ, **qv_environment(f"qvcache_det_lance_timed{TAG}", bs.QV_TIMED_CPUSET))
    cmd = [common.PY, "simulations/approximate_hits/qv_det_final.py", f"{a.cell}:{a.budget:g}", "--workers", "1", "--timed"]
    subprocess.run(cmd, cwd=REPO, env=env, check=True)
    data = json.loads((dst / "runs" / f"timed_{tag}.json").read_text())
    shutil.copy(dst / "runs" / f"timed_{tag}.json", out / f"timed_{tag}.json")
    return dict(setting=tag, cache_path_ms=float(np.mean(data["timing"]["dt_ms"])), timed_hit=float(np.mean(data["timing"]["hit"])))


def succeeds(cmd: list) -> bool:
    try:
        return subprocess.run(cmd, capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


def preflight_problems(cell: str, budget: float) -> list:
    """Missing inputs of a cell's three steps, as readable messages (empty: all present)."""
    problems = []
    if not os.environ.get("RECAL_BUCKET"):
        problems.append("RECAL_BUCKET is not set")
    lance = REPO / lance_file(cell)
    prep = RES / "online" / cell
    needed = [lance, prep / "streams.npz", prep / "q.npy", REPO / bs.backend_file(cell, 10),
              REPO / common.RES / "timing_v6" / cell / "backend_s50_lat.npy"]
    problems += [f"missing {p}" for p in needed if not Path(p).exists()]
    if lance.exists():
        with np.load(lance) as z:
            if "answer_0.95" not in z.files:
                problems.append(f"{lance} has no answer_0.95")
            elif z["answer_0.95"].shape[0] != np.load(prep / "q.npy", mmap_mode="r").shape[0]:
                problems.append(f"{lance}: rows differ from the queries of {prep}")
    tag = AKER_TAG.get((cell, budget))
    if tag:
        os.environ["RECAL_AKER_TAG"] = tag
    tuned = REPO / bs.tuned_path("aker", cell, budget)
    folder = REPO / bs.aker_tune_dir(10) / cell / f"trace_b{budget:g}_pre"
    problems += [f"missing {p}" for p in (tuned, folder) if not p.exists()]
    if not bs.QV_DIR.exists():
        problems.append(f"missing QVCache build {bs.QV_DIR}")
    if not succeeds(["docker", "image", "inspect", "qvcache-vldb26"]):
        problems.append("docker image qvcache-vldb26 is missing")
    if os.environ.get("RECAL_BUCKET"):
        label, store, tag_qv = QV_PICK[(cell, budget)]
        key = f"{s3_copy_root(label)}/{store}/{cell}/b{budget:g}/runs/full_{tag_qv}.json"
        if not succeeds(["aws", "s3", "ls", key]):
            problems.append(f"the stored QVCache run {store}/{cell}/b{budget:g}/runs/full_{tag_qv}.json is not in the tuning copy")
    return problems


def run_preflight(a) -> None:
    problems = preflight_problems(a.cell, a.budget)
    write_json(Path(a.out) / "result.json", dict(cell=a.cell, budget=a.budget, ok=not problems, problems=problems))
    if problems:
        raise SystemExit("preflight failed:\n" + "\n".join(problems))
    print("preflight ok", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("aker", "qv", "timed-new", "preflight"):
        p = sub.add_parser(name)
        p.add_argument("--cell", required=True)
        p.add_argument("--budget", type=float, required=True)
        p.add_argument("--out", required=True)
        if name == "timed-new":
            p.add_argument("--aker-dir", required=True)
            p.add_argument("--qv-dir", required=True)
    a = ap.parse_args()
    {"aker": run_aker, "qv": run_qv, "timed-new": run_timed_new, "preflight": run_preflight}[a.cmd](a)


if __name__ == "__main__":
    main()
