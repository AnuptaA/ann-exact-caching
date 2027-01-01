"""Compare stored request streams with a rebuild in a new temporary folder. Read-only on everything else.

usage: streamcheck.py <machine> <workload> [<workload> ...]
Per workload (a run_e2e_oracle_trace name, e.g. triviaqa-ip-0.6): SHA-256 of the request files, a rebuild of the prep
(online_prepare.py, no ground-truth step) and a comparison of q.npy, clusters.npy and every streams.npz array with the stored
prep. Scaling preps (<workload>-n<N>) are compared with their parent prep. Stored shift and update-schedule folders are only
listed. Each rebuild is capped at 20 minutes. Uploads one small report."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
ONLINE = Path("simulations/approximate_hits/results/online")
AKER = Path("datasets/aker")
BUCKET = os.environ["RECAL_BUCKET"]
CAP_SECONDS = 1200
DRY = os.environ.get("RECAL_STREAMCHECK_DRY") == "1"
REQUEST_SIZES = {"triviaqa-ip-sim-100k-0.6.npy": 307569368, "triviaqa-dpr-sim-100k-0.6-lineidx.npy": 400088}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(f"{arr.dtype.str}{arr.shape}".encode())
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def file_entry(path: Path) -> dict:
    if not path.is_file():
        return {"path": str(path), "present": False}
    return {"path": str(path), "present": True, "size": path.stat().st_size, "sha256": sha256_file(path)}


def find_request_files(trace_files: list[str]) -> list[dict]:
    out = []
    for name in trace_files:
        hits = [AKER / name] if (AKER / name).exists() else []
        if not hits:
            hits = [p for p in Path("/data").glob(f"**/{name}") if p.is_file()][:3]
        entry = {"name": name, "expected_size": REQUEST_SIZES.get(name), "copies": [file_entry(p) for p in hits]}
        for c in entry["copies"]:
            c["size_matches"] = entry["expected_size"] is None or c["size"] == entry["expected_size"]
        out.append(entry)
    return out


def arrays_of(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".npy":
        return {"": np.load(path)}
    with np.load(path) as z:
        return {k: z[k] for k in sorted(z.files)}


def compare_file(stored: Path, rebuilt: Path) -> dict:
    res = {"stored": file_entry(stored), "rebuilt": file_entry(rebuilt)}
    if not stored.is_file() or not rebuilt.is_file():
        res["match"] = None
        res["note"] = "stored missing" if not stored.is_file() else "rebuilt missing"
        return res
    a, b = arrays_of(stored), arrays_of(rebuilt)
    keys = sorted(set(a) | set(b))
    per_array = {}
    first = None
    for k in keys:
        if k not in a or k not in b:
            per_array[k or "array"] = {"only_in": "stored" if k in a else "rebuilt"}
        else:
            same = array_sha(a[k]) == array_sha(b[k])
            entry = {"stored": array_sha(a[k]), "rebuilt": array_sha(b[k]), "match": same,
                     "shape": list(a[k].shape), "dtype": str(a[k].dtype)}
            if not same and a[k].shape == b[k].shape:
                entry["differing_elements"] = int((a[k] != b[k]).sum())
            per_array[k or "array"] = entry
        if first is None and not per_array[k or "array"].get("match", False):
            first = k or "array"
    res["arrays"] = per_array
    res["first_differing_array"] = first
    res["match"] = first is None
    res["file_sha_match"] = res["stored"]["sha256"] == res["rebuilt"]["sha256"]
    return res


def rebuild(workload: str, tmp: Path, add_multishift: bool) -> dict:
    out = tmp / workload
    out.mkdir(parents=True)
    # online_prepare skips its exact top-R step when the file exists; the placeholder keeps this run to streams only
    np.save(out / "top500.npy", np.zeros((1, 1), dtype=np.int32))
    env = {**os.environ, "PYTHONPATH": ".", "PYTHONDONTWRITEBYTECODE": "1"}
    steps = [["--dataset", "trace", "--trace", workload, "--out", str(out), "--R", "500"]]
    if add_multishift:
        steps.append(["--add-multishift", "--out", str(out)])
    log = []
    t0 = time.time()
    for args in steps:
        cmd = [sys.executable, "simulations/approximate_hits/online_prepare.py", *args]
        try:
            done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=max(1, CAP_SECONDS - (time.time() - t0)))
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "seconds": round(time.time() - t0), "out": str(out)}
        log.append(done.returncode)
        if done.returncode != 0:
            return {"status": "failed", "returncode": done.returncode, "stderr_tail": done.stderr[-400:],
                    "seconds": round(time.time() - t0), "out": str(out)}
    return {"status": "ok", "seconds": round(time.time() - t0), "out": str(out)}


def check_workload(workload: str, tmp: Path) -> dict:
    sys.path.insert(0, str(ROOT))
    from simulations.approximate_hits.run_e2e_oracle_trace import WORKLOADS
    stored = ONLINE / workload
    res = {"workload": workload, "stored_prep": str(stored), "stored_prep_present": stored.is_dir()}
    res["request_files"] = find_request_files(WORKLOADS[workload]["trace"])
    if workload.startswith("triviaqa-ip-"):
        z = workload.rsplit("-", 1)[1]
        res["request_files"] += find_request_files([f"triviaqa-dpr-sim-100k-{z}-lineidx.npy"])
    if not stored.is_dir():
        res["rebuild"] = {"status": "skipped", "reason": "stored prep missing"}
        return res
    have_requests = all(c["copies"] for c in res["request_files"][:len(WORKLOADS[workload]["trace"])])
    if not have_requests:
        res["rebuild"] = {"status": "skipped", "reason": "request file missing on this machine"}
        return res
    if DRY:
        res["rebuild"] = {"status": "skipped", "reason": "dry"}
        return res
    stored_keys = set(arrays_of(stored / "streams.npz")) if (stored / "streams.npz").is_file() else set()
    res["rebuild"] = rebuild(workload, tmp, add_multishift="multishift" in stored_keys)
    if res["rebuild"]["status"] != "ok":
        return res
    out = tmp / workload
    res["compare"] = {name: compare_file(stored / name, out / name) for name in ("q.npy", "clusters.npy", "streams.npz")}
    meta_stored = json.loads((stored / "meta.json").read_text()) if (stored / "meta.json").is_file() else None
    meta_rebuilt = json.loads((out / "meta.json").read_text())
    res["meta_match"] = meta_stored == meta_rebuilt
    res["meta_stored"], res["meta_rebuilt"] = meta_stored, meta_rebuilt
    return res


def check_scaling(workload: str) -> list[dict]:
    parent = ONLINE / workload
    rows = []
    for child in sorted(ONLINE.glob(f"{workload}-n[0-9]*")):
        row = {"prep": child.name}
        for name in ("q.npy", "clusters.npy", "streams.npz"):
            a, b = parent / name, child / name
            row[name] = {"parent_sha256": sha256_file(a) if a.is_file() else None,
                         "child_sha256": sha256_file(b) if b.is_file() else None}
            row[name]["match"] = None if not a.is_file() or not b.is_file() else row[name]["parent_sha256"] == row[name]["child_sha256"]
        rows.append(row)
    return rows


def list_other_stored() -> dict:
    results = ONLINE.parent.parent
    found = {}
    for label, pattern in (("shift_stream_files", "**/shift_*_seed*.npz"), ("shift_prep_folders", "shifts/preps/*"),
                           ("update_schedules", "updates/preps/*_schedule.npz")):
        found[label] = sorted(str(p) for p in results.glob(pattern))[:50]
    return found


def upload(report: dict, machine: str) -> None:
    name = f"streamcheck-{machine}.json"
    path = Path("/tmp") / name
    path.write_text(json.dumps(report, indent=1))
    if DRY:
        print(f"dry: report at {path}")
        return
    done = subprocess.run(["aws", "s3", "cp", str(path), f"s3://{BUCKET}/ops/status/streamcheck/{name}", "--only-show-errors"],
                          capture_output=True, text=True)
    print(f"upload rc={done.returncode} {done.stderr[-200:]}")


def main() -> None:
    machine, workloads = sys.argv[1], sys.argv[2:]
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    tmp = Path(f"/data/streamcheck-{machine}-{stamp}")
    tmp.mkdir(parents=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    report = {"machine": machine, "started_utc": stamp, "code_commit": head, "temp_folder": str(tmp), "workloads": []}
    for w in workloads:
        entry = check_workload(w, tmp)
        entry["scaling_preps"] = check_scaling(w)
        report["workloads"].append(entry)
        print(json.dumps({k: entry.get(k) for k in ("workload", "rebuild")}), flush=True)
    report["other_stored_streams"] = list_other_stored()
    report["finished_utc"] = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    upload(report, machine)
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
