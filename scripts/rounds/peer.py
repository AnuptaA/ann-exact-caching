"""Fetch QVCache settings that another instance tuned (p04-qvcache results in S3), so this instance can run the timed step.

  python scripts/rounds/peer.py fetch-qv CELL BUDGET [--wait-minutes N]
  python scripts/rounds/peer.py fetch-run CELL BUDGET SETTING S3_URI_OF_FULL_RUN_JSON SUFFIX
  python scripts/rounds/peer.py fetch-inputs
  python scripts/rounds/peer.py fetch-lance
  python scripts/rounds/peer.py fetch-aker-drift CELL BUDGET STREAM
  python scripts/rounds/peer.py skip-markers CELL BUDGET [CELL BUDGET ...]

Looks for <cell>_b<budget>_final/final.json and <cell>_b<budget>_tuned/<tuned json> under each label in
RECAL_PEER_LABELS (default triviaqa2,triviaqa-medrag,triviaqa-laion), in RECAL_PEER_S3 (default the round S3 base). Writes final.json,
the tuned json and the runs/full_<setting>.json stub (its args) that qv_det_final.py --timed reads.

fetch-inputs copies the TriviaQA inputs (inputs/final/triviaqa in the results bucket) into the repo layout of an instance that
did not prepare them: base vectors, DiskANN labels, PQ files, preps, tuned Aker settings. Existing files of other datasets are
kept; tuned_settings.json is merged by key.

fetch-lance copies the LanceDB labels (lance.npz and lance.json) of both TriviaQA cells and the S3 read counts of the depth curve
(lance_s3_reads.json, which the report leaves out without an error when it is missing). Existing files are kept.

fetch-aker-drift copies the untimed Aker and Proximity+ drift runs of p03-aker from the first peer label that has them into
this instance's run folder, where p12-drift looks for them.

skip-markers creates the done-marker files of a p04-qvcache cell, so a p04-qvcache run that has not reached the cell skips
its untimed steps (the cell runs on another instance). Run it only for cells that have not started.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import baseline_settings as bs
import common

LABELS = os.environ.get("RECAL_PEER_LABELS", "triviaqa2,triviaqa-medrag,triviaqa-laion,triviaqa-spacev").split(",")
POLL_SECONDS = 300


def peer_base():
    return os.environ.get("RECAL_PEER_S3") or common.S3


def read_s3(uri: str):
    done = subprocess.run(["aws", "s3", "cp", uri, "-", "--only-show-errors"], capture_output=True, text=True)
    return json.loads(done.stdout) if done.returncode == 0 and done.stdout.strip() else None


def find_peer(cell: str, budget: float):
    """(final, tuned) of the first label that has both, or None.

    With RECAL_PEER_SUFFIX (an extended confirm), final{suffix}.json comes from <key>_extconfirm of RECAL_PEER_FINAL_ROUND
    (default pbcc2-qvcache-retune) and the setting's args from <key>_extexport/ext_args.json of RECAL_PEER_ROUND."""
    key = f"{cell}_b{budget:g}"
    suffix = os.environ.get("RECAL_PEER_SUFFIX", "")
    tuned_name = bs.tuned_path("qvcache", cell, budget).name
    for label in LABELS:
        root = f"{peer_base()}/{os.environ.get('RECAL_PEER_ROUND', 'p04-qvcache')}/{label}"
        if suffix:
            confirm_root = f"{peer_base()}/{os.environ.get('RECAL_PEER_FINAL_ROUND', 'pbcc2-qvcache-retune')}/{label}"
            final = read_s3(f"{confirm_root}/{key}_extconfirm/final{suffix}.json")
            tuned = read_s3(f"{root}/{key}_extexport/ext_args.json") if final else None
        else:
            final = read_s3(f"{root}/{key}_final/final.json")
            tuned = read_s3(f"{root}/{key}_tuned/{tuned_name}") if final else None
        if final and tuned and final.get("setting") and tuned.get("setting") == final["setting"]:
            return final, tuned
    return None


def write_peer(cell: str, budget: float, final: dict, tuned: dict) -> None:
    d = common.REPO / bs.qv_cell_dir(cell, budget)
    suffix = os.environ.get("RECAL_PEER_SUFFIX", "")
    (d / "runs").mkdir(parents=True, exist_ok=True)
    (d / f"final{suffix}.json").write_text(json.dumps(final, indent=1))
    pca = d.parent / "base_pca100k.bin"     # the workload's PCA sample is seeded and the same on every instance
    if pca.exists() and not (d / pca.name).exists():
        os.link(pca, d / pca.name)
    (d / "runs" / f"full_{final['setting']}.json").write_text(json.dumps({"args": tuned["args"]}, indent=1))
    if suffix:
        return
    path = common.REPO / bs.tuned_path("qvcache", cell, budget)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tuned, indent=1))


def fetch_qv(cell: str, budget: float, wait_minutes: float) -> int:
    deadline = time.time() + wait_minutes * 60
    while True:
        found = find_peer(cell, budget)
        if found:
            write_peer(cell, budget, *found)
            print(f"fetched QVCache setting {found[0]['setting']} for {cell}@{budget:g}", flush=True)
            return 0
        if time.time() >= deadline:
            print(f"no peer QVCache result for {cell}@{budget:g} under {LABELS}", flush=True)
            return 1
        time.sleep(POLL_SECONDS)


def input_syncs() -> list[tuple[str, str, list[str]]]:
    """(source under inputs/final/triviaqa, destination in the repo, extra sync arguments)."""
    res = common.RES
    pq_only = ["--exclude", "*", "--include", "ann_pq_*", "--include", "ann_metadata.bin"]
    return [
        ("datasets/aker", "datasets/aker", ["--exclude", "SHA256SUMS*"]),
        ("diskann/results/backends", f"{res}/backends", []),
        ("diskann/index_study/aker_tqa/index", f"{res}/backends/index_study/aker_tqa/index", pq_only),
        ("diskann/index_study/aker_tqa/index_tp5k", f"{res}/backends/index_study/aker_tqa/index_tp5k", []),
        ("results/online", f"{res}/online", []),
        ("results/tuning_core", f"{res}/tuning_core", []),
        ("results/baselines/tuned", f"{res}/baselines/tuned", []),
    ]


def merge_tuned_settings(incoming: dict, path: Path) -> None:
    data = json.loads(path.read_text()) if path.exists() else {}
    for key, value in incoming.items():
        data.setdefault(key, {}).update(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True))


def fetch_inputs() -> int:
    bucket = os.environ.get("RECAL_BUCKET")
    if not bucket:
        raise SystemExit("set RECAL_BUCKET")
    root = f"s3://{bucket}/inputs/final/triviaqa"
    for src, dst, extra in input_syncs():
        (common.REPO / dst).mkdir(parents=True, exist_ok=True)
        rc = subprocess.run(["aws", "s3", "sync", f"{root}/{src}", str(common.REPO / dst), "--only-show-errors", *extra]).returncode
        if rc != 0:
            print(f"sync of {src} failed (rc {rc})", flush=True)
            return rc
    base = common.REPO / "datasets" / "aker"
    link = base / "sphere-ip-10m-f32.npy"
    if not link.exists():
        link.symlink_to("sphere-ip-10m.npy")
    incoming = read_s3(f"{root}/results/baselines/tuned_settings.json")
    if incoming:
        merge_tuned_settings(incoming, common.REPO / common.RES / "baselines" / "tuned_settings.json")
    print("TriviaQA inputs in place", flush=True)
    return 0


LANCE_CELLS = ("triviaqa-ip-0.6", "triviaqa-ip-0.99")


def fetch_lance() -> int:
    bucket = os.environ.get("RECAL_BUCKET")
    if not bucket:
        raise SystemExit("set RECAL_BUCKET")
    dst = common.REPO / common.RES / "backends"
    dst.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(["aws", "s3", "sync", f"s3://{bucket}/inputs/final/triviaqa/lance/backends", str(dst), "--only-show-errors"]).returncode
    for cell in LANCE_CELLS:
        reads = common.REPO / common.RES / "timing_v6" / f"{cell}-lance" / "depth" / "lance_s3_reads.json"
        src = f"s3://{bucket}/runs/final/backend/triviaqa/results/timing_v6/{cell}-lance/depth/lance_s3_reads.json"
        if not reads.exists():
            reads.parent.mkdir(parents=True, exist_ok=True)
            rc = rc or subprocess.run(["aws", "s3", "cp", src, str(reads), "--only-show-errors"]).returncode
        if not (dst / f"{cell}-lance" / "lance.npz").exists() or not (dst / f"{cell}-lance" / "lance.json").exists() or not reads.exists():
            print(f"missing LanceDB files for {cell}", flush=True)
            rc = rc or 1
    if rc == 0:
        print("LanceDB labels and S3 read counts in place", flush=True)
    return rc


def fetch_aker_drift(cell: str, budget: float, stream: str) -> int:
    """Copy the Aker and Proximity+ drift runs of p03-aker (timed or untimed) from the first label that has them."""
    labels = LABELS + ["triviaqa"]
    for mode in ("aker", "prox"):
        found = False
        for kind in ("timed", "untimed"):
            name = f"{cell}_b{budget:g}_{mode}_{kind}_{stream}"
            dst = common.RUNS / "p03-aker" / "triviaqa" / name / "out"
            for label in labels:
                dst.mkdir(parents=True, exist_ok=True)
                src = f"{peer_base()}/p03-aker/{label}/{name}/out"
                subprocess.run(["aws", "s3", "sync", src, str(dst), "--only-show-errors"])
                if (dst / "aker.json").exists():
                    found = True
                    break
            if found:
                break
        if not found:
            print(f"no peer drift run for {cell} {mode} {stream} under {labels}", flush=True)
            return 1
    print("fetched the Aker and Proximity+ drift runs", flush=True)
    return 0


def p04_markers(cell: str, budget: float) -> list[Path]:
    """Marker files of the untimed steps of one p04-qvcache cell (k = 10, T = 0.9)."""
    spec = importlib.util.spec_from_file_location("p04_jobs", Path(__file__).parent / "p04-qvcache" / "jobs.py")
    p04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p04)
    paths = [m for _, _, m, _ in p04.pipeline("triviaqa", cell, budget, 10)]
    paths.append(str(bs.tuned_path("qvcache", cell, budget)))
    return [common.REPO / p for p in paths]


def skip_markers(pairs: list[tuple[str, float]]) -> int:
    for cell, budget in pairs:
        if (common.REPO / bs.qv_cell_dir(cell, budget)).exists():
            print(f"{cell}@{budget:g}: cell folder exists, cell may have started; no markers written", flush=True)
            return 1
    for cell, budget in pairs:
        for path in p04_markers(cell, budget):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
            print(path, flush=True)
    return 0


def fetch_run(cell: str, budget: float, setting: str, src: str, suffix: str) -> int:
    """Writes final{suffix}.json and the runs/full_<setting>.json stub from one full-stream run file in S3 (src), so that
    qv_det_final.py --timed --out-suffix <suffix> can time that setting."""
    run = read_s3(src)
    if not run or run.get("args") is None:
        print(f"no full-stream run at {src}", flush=True)
        return 1
    d = common.REPO / bs.qv_cell_dir(cell, budget)
    (d / "runs").mkdir(parents=True, exist_ok=True)
    final = dict(workload=cell, budget=f"{budget:g}", setting=setting, hit_mean=run["hit_rate"], retention_mean=run["retention"],
                 meets_target_fresh=run["retention"] >= 0.89)
    (d / f"final{suffix}.json").write_text(json.dumps(final, indent=1))
    (d / "runs" / f"full_{setting}.json").write_text(json.dumps({"args": run["args"]}, indent=1))
    print(f"fetched {setting} for {cell}@{budget:g}: hit {run['hit_rate']:.4f} retention {run['retention']:.4f}", flush=True)
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch-qv", "fetch-run", "fetch-inputs", "fetch-lance", "fetch-aker-drift", "skip-markers"])
    ap.add_argument("items", nargs="*")
    ap.add_argument("--wait-minutes", type=float, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "fetch-run":
        return fetch_run(a.items[0], float(a.items[1]), a.items[2], a.items[3], a.items[4])
    if a.cmd == "fetch-inputs":
        return fetch_inputs()
    if a.cmd == "fetch-lance":
        return fetch_lance()
    if a.cmd == "fetch-aker-drift":
        return fetch_aker_drift(a.items[0], float(a.items[1]), a.items[2])
    if a.cmd == "skip-markers":
        return skip_markers([(c, float(b)) for c, b in zip(a.items[::2], a.items[1::2])])
    return fetch_qv(a.items[0], float(a.items[1]), a.wait_minutes)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
