"""Shared pieces of the experiment rounds: cells, the command of one run, and a parallel idempotent runner.

A round is scripts/rounds/<round>/ with BRANCH, jobs.py (jobs(dataset) -> [(name, sets)]) and one <dataset>.sh per dataset.
Environment: RECAL_REPO (/data/thesis), RECAL_PY (.venv-core/bin/python), RECAL_RES (results folder, relative to the repo),
RECAL_RUNS (/data/runs/final), RECAL_LOGS (/data/logs), RECAL_PAR (jobs at once), RECAL_JOB_TIMEOUT (seconds), RECAL_S3
(s3://$RECAL_BUCKET/runs/final)."""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(os.environ.get("RECAL_REPO", "/data/thesis"))
sys.path.insert(0, str(REPO))

from simulations.approximate_hits.deep_rule import EXACT_DEEP, deep_rule
from simulations.approximate_hits.final_jobs import L
from simulations.approximate_hits.online_sim import make_parser
from simulations.approximate_hits.presets import as_sets
from simulations.approximate_hits.rerun_cmd import apply_sets, command

PY = os.environ.get("RECAL_PY", ".venv-core/bin/python")
RES = os.environ.get("RECAL_RES", "simulations/approximate_hits/results")
RUNS = Path(os.environ.get("RECAL_RUNS", "/data/runs/final"))
LOGS = Path(os.environ.get("RECAL_LOGS", "/data/logs"))
BUCKET = os.environ.get("RECAL_BUCKET")
S3 = os.environ.get("RECAL_S3") or (f"s3://{BUCKET}/runs/final" if BUCKET else None)
S3_LABEL = os.environ.get("RECAL_S3_LABEL")     # result folder name in S3 instead of the dataset (the second TriviaQA instance)


def s3_dir(rnd, dataset):
    return f"{S3}/{rnd}/{S3_LABEL or dataset}"
PRESET = "final"
PRESET_V6 = "final-v6"
# Dry run (RECAL_DRY=1): one cell per dataset, one job of each kind, short streams; the same scripts, so crashes, paths and
# arguments are exercised without the matrix.
DRY = os.environ.get("RECAL_DRY") == "1"
DRY_QUERIES = int(os.environ.get("RECAL_DRY_QUERIES", 30000))

# dataset -> (cell, budget fraction) of the smoke round and the default cell of later rounds
CELLS = {
    "spacev": ("spacev-aker-0.6", 0.01),
    "triviaqa": ("triviaqa-ip-0.6", 0.01),
    "laion": ("rc-diffusiondb", 0.01),
    "medrag": ("medrag-ip-100k", 0.001),
}
PARALLEL = {"spacev": 4, "triviaqa": 4, "laion": 4, "medrag": 6, "scale": 4}


# Upper end of the per-cell values in DESIGN.md (tune_core.py output replaces them when present).
EF1_DESIGN = {"spacev": 64, "triviaqa": 64, "rc-diffusiondb": 256, "medrag-ip-100k": 16}


def dry_tag() -> str:
    """Suffix of every results folder a dry run writes, so it never mixes with real ones nor with other dry runs."""
    if not DRY:
        return ""
    return f"_{RUNS.name}" if RUNS.name != "final" else "_dry"


def tuning_file(cell, budget, variant=None):
    """Where a tuning is written (dry: its own folder)."""
    tail = f"_{variant}" if variant else ""
    return RES + f"/tuning_core{dry_tag()}/{cell}/b{budget:g}{tail}.json"


def tuning_input(cell, budget, variant=None):
    """Where a tuning is read: a dry run prefers its own file and falls back to the real one."""
    path = tuning_file(cell, budget, variant)
    if DRY and not (REPO / path).exists():
        tail = f"_{variant}" if variant else ""
        return RES + f"/tuning_core/{cell}/b{budget:g}{tail}.json"
    return path


def state_file(cell, budget, variant=None):
    tail = f"_{variant}" if variant else ""
    return f"{RES}/timing_v4{dry_tag()}/{cell}/state_b{budget:g}{tail}.npz"


def family(cell):
    return "spacev" if cell.startswith("spacev") else "triviaqa" if cell.startswith("triviaqa") else cell


PQ_DIR = {"spacev": "backends/spacev10m/diskann", "triviaqa": "backends/index_study/aker_tqa/index",
          "rc-diffusiondb": "backends/rc-diffusiondb/diskann", "medrag-ip-100k": "backends/medrag-ip/diskann"}
SCALE_DISKANN = os.environ.get("RECAL_SCALE_DISKANN") == "1"     # scaling cells with DiskANN labels and their own index
SCALE_FULL = os.environ.get("RECAL_SCALE_FULL") == "1"          # full-stream scaling runs (no request cap)
SCALE_MAXQ = None if SCALE_FULL else 40000      # requests of every scaling run (prefix of the stream)


def scale_size(cell):
    m = re.search(r"-n(\d+)$", cell)
    return int(m.group(1)) if m else None


def pq_dir(cell):
    """Folder of the PQ files a cell's runs read: the index of its own size for scaling cells with DiskANN labels."""
    n = scale_size(cell)
    if SCALE_DISKANN and n is not None and n != 10_000_000:
        return f"backends/spacev-n{n}/diskann"
    return PQ_DIR[family(cell)]


DEEP_R = 100     # deep list asked on every miss (r07/r07b: the best value that meets the recall constraint)


def base_sets(cell, budget, out, max_queries=None, threads=1, seed=0, labels=True, variant=None, design_ef1=False,
              tuning_cell=None, deep=None):
    """Every option of a run that the final preset does not set: the cell's data, size and labels.
    deep = (R, max_ball_k) overrides the legacy rule (DEEP_R capped by the nominal search list)."""
    fam = family(cell)
    if deep is None:
        R = min(DEEP_R, L[fam])
        kmax = 500 if R >= 500 else 100 if R >= 128 else 50
    else:
        R, kmax = deep
    sets = [f"prep={RES}/online/{cell}", "stream=trace", f"budget={budget}", f"R={R}", f"max_ball_k={kmax}", "warmup=none",
            f"out={out}", f"core_threads={threads}", f"seed={seed}"]
    if labels:       # update cells run on the exact backend: online_sim refuses index labels with a changing database
        sets += [f"backend_file={RES}/backends/{cell}/diskann.npz", "backend_target=0.95"]
    tuning = REPO / tuning_input(tuning_cell or cell, budget, variant)
    if tuning.exists():
        ef1 = json.loads(tuning.read_text())["stage1"]["ef"]
    elif design_ef1 and not variant:
        ef1 = EF1_DESIGN[family(cell)]
        print(f"core_ef1={ef1} from the design table for {cell} (the tuning rounds start from it)", flush=True)
    else:
        raise SystemExit(f"no tuned ef1 for {cell} b{budget:g}{' ' + variant if variant else ''}: {tuning}")
    sets.append(f"core_ef1={ef1}")
    sets.append(f"core_pq_dir={RES}/{pq_dir(cell)}")
    if max_queries or DRY:
        sets.append(f"max_queries={max_queries or DRY_QUERIES}")
    return sets


def cell_search_list(cell):
    """The cell's tuned DiskANN search list (diskann.json of its backend)."""
    from simulations.approximate_hits.workloads import get
    return get(cell).backend_info()["L"]


def deep_for(cell, backend="diskann", search_list=None):
    """(R, max_ball_k) of the final-v6 preset: the rule on the tuned search list for a DiskANN backend, else the fixed pair."""
    if backend != "diskann":
        return EXACT_DEEP
    return deep_rule(cell_search_list(cell) if search_list is None else search_list)


def v6_sets(cell, budget, out, backend="diskann", search_list=None, **kw):
    """preset=final-v6 and the cell options of a run: R and max_ball_k from the rule; the exact backend (labels=False) and
    LanceDB (backend="lance") keep R = 100, max_ball_k = 50."""
    if backend == "diskann" and kw.get("labels", True) is False:
        backend = "exact"
    return [f"preset={PRESET_V6}"] + base_sets(cell, budget, out, deep=deep_for(cell, backend, search_list), **kw)


def job_kind(cell, name):
    """A job name without its cell prefix and seed suffix (the arm)."""
    kind = name[len(cell) + 1:] if name.startswith(cell + "_") else name
    return re.sub(r"_s\d+$", "", kind)


def dry_trim(cells, jobs_of):
    """Dry run: the first cell, and the first job of each kind in it. jobs_of(cell, budget) -> [(name, sets)]."""
    cell, budget = cells[0]
    seen, out = set(), []
    for name, sets in jobs_of(cell, budget):
        kind = job_kind(cell, name)
        if kind not in seen:
            seen.add(kind)
            out.append((name, sets))
    return [(cell, budget)], out


def run_command(sets):
    """sets may hold one preset=<name> entry (default: final); the command lists every option, so it does not depend on it later."""
    name = next((s.split("=", 1)[1] for s in sets if s.startswith("preset=")), PRESET)
    sets = [s for s in sets if not s.startswith("preset=")]
    base = vars(make_parser().parse_args(["--preset", name]))
    return command(apply_sets(base, as_sets(name) + sets), python=PY)


# Timed-arm blocks: each arm owns two whole physical cores (both hyperthreads: 4 logical CPUs), so no two arms share a core.
# QVCache's block is its docker cpuset. The value is the arm's slot; physical cores 12-15 stay free for the system.
TIMED_BLOCKS = {
    "recal": 0,
    "qvcache": 1,
    "aker": 2,
    "proximity": 3,
    "diskann": 4,
    "node": 5,
}
PHYSICAL_CORES_PER_BLOCK = 2
SYSFS_CPU = Path("/sys/devices/system/cpu")


def parse_cpu_list(spec):
    """'0,1,16-17' -> [0, 1, 16, 17]."""
    cpus = []
    for part in spec.strip().split(","):
        lo, _, hi = part.partition("-")
        cpus += range(int(lo), int(hi or lo) + 1)
    return cpus


def sibling_groups():
    """Logical CPUs grouped by physical core, ordered by lowest CPU id. Read from sysfs; without it (the laptop) the 32-vCPU
    instance layout is assumed: CPU n and n + 16 share a core."""
    groups = set()
    for path in SYSFS_CPU.glob("cpu[0-9]*/topology/thread_siblings_list"):
        groups.add(tuple(sorted(parse_cpu_list(path.read_text()))))
    if not groups:
        groups = {(i, i + 16) for i in range(16)}
    return sorted(groups)


def block_cores(arm):
    """Logical CPU ids of an arm's block; RECAL_BLOCK_<ARM> (a CPU list such as 0-3 or 0,1,16,17) overrides it."""
    spec = os.environ.get(f"RECAL_BLOCK_{arm.upper()}")
    if spec:
        return parse_cpu_list(spec)
    groups = sibling_groups()
    first = TIMED_BLOCKS[arm] * PHYSICAL_CORES_PER_BLOCK
    chosen = groups[first:first + PHYSICAL_CORES_PER_BLOCK]
    if len(chosen) < PHYSICAL_CORES_PER_BLOCK:
        raise SystemExit(f"no cores for the {arm} block: {len(groups)} physical cores, need {first + PHYSICAL_CORES_PER_BLOCK}")
    return sorted(cpu for group in chosen for cpu in group)


def block_spec(arm):
    return ",".join(str(cpu) for cpu in block_cores(arm))


LATENCY_PROVENANCE = "latency_host.json"
LATENCY_DRIVER = "scripts/rounds/p01e-latency/driver.py"


def own_latency():
    """RECAL_OWN_LATENCY=1: this machine measures the DiskANN latency files its timed steps compose, and uses no others."""
    return os.environ.get("RECAL_OWN_LATENCY") == "1"


def own_latency_dir(cell):
    return f"{RES}/timing_v6/{cell}"


def require_own_latency(lat_path):
    """With RECAL_OWN_LATENCY=1 a latency file must come from a measurement made on this host."""
    if not own_latency():
        return
    import socket

    mark = Path(lat_path).parent / LATENCY_PROVENANCE
    try:
        host = json.loads((REPO / mark).read_text())["host"]
    except (OSError, KeyError, ValueError):
        raise SystemExit(f"{lat_path}: no record that this machine measured it ({mark})")
    if host != socket.gethostname():
        raise SystemExit(f"{lat_path} was measured on {host}, not on {socket.gethostname()}")


def own_latency_steps(cell):
    """Node check and normal + deep latency of the cell at its base node cache, into timing_v6/<cell> (only with RECAL_OWN_LATENCY=1)."""
    if not own_latency():
        return []
    out = own_latency_dir(cell)
    check = f"{out}/nodes_check.json"
    drv = f"{PY} {LATENCY_DRIVER}"
    return [(f"{cell}_own_latency_check", f"{drv} check --cell {cell} --out {check}", check, []),
            (f"{cell}_own_latency", f"{drv} latency --cell {cell} --check {check} --out {out}", f"{out}/{LATENCY_PROVENANCE}", [])]


def pin_command(cmd, arm):
    """cmd run on the arm's core block: taskset goes right before the interpreter, after any env assignments."""
    return cmd.replace(PY, f"taskset -c {block_spec(arm)} {PY}", 1)


def missing_inputs(sets):
    """Input files a run needs that are not there (checked before the run starts)."""
    kv = dict(s.split("=", 1) for s in sets)
    need = [kv["prep"]] + ([kv["backend_file"]] if "backend_file" in kv else [])
    if kv.get("data_change", "none") != "none":
        need.append(f"{kv['prep']}/data_{kv['data_change']}.npz")
    return [p for p in need if not (REPO / p).exists()]


CORE_DIR = REPO / "simulations" / "approximate_hits" / "cachecore"
CORE_SOURCE_SUFFIXES = (".cpp", ".h", ".hpp", ".sh")
SRC_HASH_FILE = "_cachecore.srchash"
SO_HASH_FILE = "_cachecore.sohash"


def core_source_hash():
    """SHA-256 over the relative path and content of every source file that goes into the core build."""
    h = hashlib.sha256()
    for path in sorted(CORE_DIR.rglob("*")):
        if path.is_file() and path.suffix in CORE_SOURCE_SUFFIXES and "__pycache__" not in path.parts:
            h.update(str(path.relative_to(CORE_DIR)).encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def core_binary():
    found = sorted(CORE_DIR.glob("_cachecore*.so"))
    return found[0] if found else None


def core_so_hash():
    so = core_binary()
    return hashlib.sha256(so.read_bytes()).hexdigest() if so else None


def core_record():
    """Hashes recorded in every job record: the core source as checked out and the compiled core as loaded."""
    so = core_binary()
    return {"core_src_hash": core_source_hash(),
            "core_so_hash": core_so_hash(),
            "core_built_from": (CORE_DIR / SRC_HASH_FILE).read_text().strip() if (CORE_DIR / SRC_HASH_FILE).exists() else None}


def core_has_bindings():
    """True if the compiled cache core has every binding the code needs."""
    code = ("from simulations.approximate_hits.cachecore import _cachecore as c; "
            "print(all(hasattr(c.Core, n) for n in ('graph_bytes', 'center_graph_bytes', 'center_search', 'set_center_m', 'shell_index_valid', 'set_scan_frac', 'set_n_balls')))")
    out = subprocess.run([PY, "-c", code], cwd=REPO, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(REPO)))
    return out.stdout.strip() == "True"


def core_is_current():
    """True if the compiled core was built from the checked-out source and by this module (hash files next to the .so: the source
    hash and the binary's own hash, so a .so rebuilt elsewhere from other source is not trusted) and has every binding.
    A stale .so is gitignored and survives a pull, and a new charge in the source adds no binding."""
    hash_file, so_file = CORE_DIR / SRC_HASH_FILE, CORE_DIR / SO_HASH_FILE
    if core_binary() is None or not hash_file.exists() or hash_file.read_text().strip() != core_source_hash():
        return False
    if not so_file.exists() or so_file.read_text().strip() != core_so_hash():
        return False
    return core_has_bindings()


# Pins from envs/core.txt on main (versions recorded for the C++ core and the simulator). hnswlib is not pinned there:
# 0.8.0 is what .venv-core has on the laptop; an existing install is kept, only a missing one is installed at that version.
PINNED = {"scikit-learn": "1.6.1", "scipy": "1.13.1"}
KEEP_IF_PRESENT = {"hnswlib": "0.8.0"}
RECORDED = ("numpy", "scipy", "scikit-learn", "hnswlib", "pybind11")


def installed_versions():
    code = ("import importlib.metadata as m, json\n"
            "out = {}\n"
            f"for d in {list(RECORDED)!r}:\n"
            "    try:\n        out[d] = m.version(d)\n    except m.PackageNotFoundError:\n        out[d] = None\n"
            "print(json.dumps(out))")
    out = subprocess.run([PY, "-c", code], cwd=REPO, capture_output=True, text=True)
    return json.loads(out.stdout)


def packages_to_install(versions):
    want = [f"{d}=={v}" for d, v in PINNED.items() if versions.get(d) != v]
    return want + [f"{d}=={v}" for d, v in KEEP_IF_PRESENT.items() if versions.get(d) is None]


def installer():
    """pip when the environment has it, else uv (the instances' venvs come from uv and may have no pip); None if neither."""
    py = os.path.abspath(REPO / PY)
    if subprocess.run([PY, "-m", "pip", "--version"], cwd=REPO, capture_output=True).returncode == 0:
        return [PY, "-m", "pip", "install", "-q"]
    if shutil.which("uv"):
        return ["uv", "pip", "install", "-q", "--python", py]
    return None


def ensure_packages():
    """Installs the pinned versions of what is missing or differs. Where nothing can install (no pip, no uv), a missing package
    stops the round and a version that only differs is reported and recorded in job.json."""
    versions = installed_versions()
    want = packages_to_install(versions)
    if want:
        cmd = installer()
        if cmd is None:
            missing = [w for w in want if versions.get(w.split("==")[0]) is None]
            if missing:
                raise SystemExit(f"cannot install {missing}: no pip and no uv in the environment")
            print(f"WARNING: no installer; versions differ from the pins: {want} (have {versions})", flush=True)
            return
        print("installing", " ".join(want), flush=True)
        subprocess.run(cmd + want, cwd=REPO, check=True)


def ensure_core():
    """Rebuilds the core at every round start unless it was built from exactly this source."""
    if core_is_current():
        print(f"cache core current (source {core_source_hash()[:12]})", flush=True)
        return
    print("rebuilding the cache core", flush=True)
    (CORE_DIR / SRC_HASH_FILE).unlink(missing_ok=True)
    (CORE_DIR / SO_HASH_FILE).unlink(missing_ok=True)
    subprocess.run(["sh", "simulations/approximate_hits/cachecore/build.sh"], cwd=REPO, check=True, env=dict(os.environ, PY=os.path.abspath(REPO / PY)))
    if not core_has_bindings():
        raise SystemExit("cache core still lacks the required bindings after a rebuild")
    (CORE_DIR / SRC_HASH_FILE).write_text(core_source_hash() + "\n")
    (CORE_DIR / SO_HASH_FILE).write_text(core_so_hash() + "\n")


def commit():
    out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def sync(src, dst):
    try:
        return subprocess.run(["aws", "s3", "sync", str(src), dst, "--only-show-errors"]).returncode
    except FileNotFoundError:
        return 127


def archive_previous(out):
    """Moves the record and log of an earlier attempt aside, so a rerun never overwrites them."""
    stamp = time.strftime("%Y%m%dT%H%M%S")
    for fname in ("job.json", "log.txt"):
        path = out / fname
        if path.exists():
            path.rename(out / f"{path.stem}.{stamp}{path.suffix}")


def note_skipped(out, why):
    """Appends one entry to job.skipped.json; the original job record stays as it is."""
    path = out / "job.skipped.json"
    entries = json.loads(path.read_text()) if path.exists() else []
    entries.append({"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": commit(), "why": why, **core_record()})
    path.write_text(json.dumps(entries, indent=1))


def set_marker(out, rc):
    """DONE or FAILED for this attempt; the marker of the other kind (a stale FAILED after a rerun) is removed."""
    keep, drop = ("DONE", "FAILED") if rc == 0 else ("FAILED", "DONE")
    (out / drop).unlink(missing_ok=True)
    (out / keep).write_text(f"rc {rc}\n")


def run_job(rnd, dataset, name, sets, timeout):
    out = RUNS / rnd / dataset / name
    log_dir = LOGS / rnd
    log_dir.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        note_skipped(out, "DONE exists")
        return name, "skipped"
    gone = missing_inputs(sets)
    out.mkdir(parents=True, exist_ok=True)
    if gone:
        (out / "FAILED").write_text("missing inputs: " + ", ".join(gone) + "\n")
        sync(out, f"{s3_dir(rnd, dataset)}/{name}")
        return name, "missing: " + ", ".join(gone)
    for item in sets:
        if item.startswith("save_state="):
            (REPO / item.split("=", 1)[1]).parent.mkdir(parents=True, exist_ok=True)
    archive_previous(out)
    cmd = run_command(sets)
    meta = {"round": rnd, "dataset": dataset, "job": name, "sets": sets, "command": cmd, "git_commit": commit(),
            **core_record(), "packages": installed_versions(), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "job.json").write_text(json.dumps(meta, indent=1))
    t0 = time.time()
    with open(log_dir / f"{dataset}_{name}.log", "w") as log:
        try:
            rc = subprocess.run(cmd, shell=True, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, timeout=timeout,
                                env=dict(os.environ, PYTHONPATH=str(REPO))).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    meta.update(returncode=rc, seconds=round(time.time() - t0, 1))
    (out / "job.json").write_text(json.dumps(meta, indent=1))
    set_marker(out, rc)
    subprocess.run(["cp", str(log_dir / f"{dataset}_{name}.log"), str(out / "log.txt")])
    sync(out, f"{s3_dir(rnd, dataset)}/{name}")
    return name, "ok" if rc == 0 else f"failed rc {rc}"


def aker_timed_run(dataset):
    """The round whose outputs hold the timed Aker and Proximity+ runs (the name has to sort after the dataset's latest round: TriviaQA has only reached p01e)."""
    return {"medrag": "p24-aker-timed", "triviaqa": "p03c-aker-timed"}.get(dataset, "p16c-aker-timed")


TIMED_STEP = re.compile(r"(^|_)timed|_replay|own_latency|nodes_check")


def is_timed_step(name):
    return bool(TIMED_STEP.search(name))


def wanted_step(name):
    """RECAL_STEPS=untimed or timed keeps only that kind of post step; unset keeps all."""
    kind = os.environ.get("RECAL_STEPS")
    if kind not in (None, "", "untimed", "timed"):
        raise SystemExit(f"RECAL_STEPS must be untimed or timed, not {kind!r}")
    return not kind or is_timed_step(name) == (kind == "timed")


def wanted_cells(cells):
    """RECAL_CELLS=cell:budget,cell:budget keeps only those cells; unset keeps all."""
    spec = os.environ.get("RECAL_CELLS")
    if not spec:
        return cells
    keep = {(c, float(b)) for c, b in (item.rsplit(":", 1) for item in spec.split(","))}
    chosen = [(c, b) for c, b in cells if (c, float(b)) in keep]
    if len(chosen) != len(keep):
        raise SystemExit(f"RECAL_CELLS names a cell this round does not have: {spec}")
    return chosen


def run_post(rnd, dataset, name, cmd, marker, keep):
    """A command run after the jobs (one at a time): not run when its marker file exists; files in keep are copied to the run folder.
    An existing job record and log are never overwritten: a skipped step adds an entry to job.skipped.json, a rerun archives them."""
    out = RUNS / rnd / dataset / name
    out.mkdir(parents=True, exist_ok=True)
    skipped = (REPO / marker).exists()
    log_path = LOGS / rnd / f"{dataset}_{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if skipped:
        rc = 0
        if not log_path.exists():
            log_path.write_text(f"skipped: {marker} exists\n")
        if (out / "job.json").exists():
            note_skipped(out, f"{marker} exists")
    else:
        archive_previous(out)
        with open(log_path, "w") as log:
            rc = subprocess.run(cmd, shell=True, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONPATH=str(REPO))).returncode
    for path in keep:
        if (REPO / path).exists():
            subprocess.run(["cp", str(REPO / path), str(out)])
    if not (out / "log.txt").exists():
        subprocess.run(["cp", str(log_path), str(out / "log.txt")])
    if not (out / "job.json").exists():
        (out / "job.json").write_text(json.dumps({"round": rnd, "dataset": dataset, "job": name, "command": cmd,
                                                  "git_commit": commit(), **core_record(), "packages": installed_versions(),
                                                  "returncode": rc, "skipped": skipped}, indent=1))
    if not (skipped and (out / "DONE").exists()):
        set_marker(out, rc)
    sync(out, f"{s3_dir(rnd, dataset)}/{name}")
    return name, "skipped" if skipped else ("ok" if rc == 0 else f"failed rc {rc}")


WORKING_STATE = ("cand_ids", "scoring_set", "cal_labels", "credits")


def working_state_report(run_dir):
    """Real uncharged state of one run in bytes (largest over the batches), and as a share of the charged budget when the run
    uses bytes accounting. cand_vectors is simulator-only and left out."""
    path = Path(run_dir) / "ogreedy.json"
    if not path.exists():
        return None
    log = json.loads(path.read_text()).get("log")
    if not log:
        return None
    parts = {k: max((b["aux_bytes"][k] for b in log if b.get("aux_bytes")), default=0) for k in WORKING_STATE}
    total = sum(parts.values())
    charged = max((sum(b["charged_bytes"].values()) for b in log if b.get("charged_bytes")), default=0)
    return dict(parts, total=total, budget_bytes=charged or None, share_of_budget=total / charged if charged else None)


ROUND_LOCK = "/tmp/recal_round.lock"


def hold_round_lock(path: str = ROUND_LOCK):
    """Exclusive lock for the life of the process: two rounds on one instance would share cores and disk, and a timed step
    must run alone. Returns the open file (keep it), or exits when another round holds the lock."""
    import fcntl
    lock = open(path, "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"another round is running on this instance (lock {path}); not starting")
    return lock


def main(rnd, dataset):
    if not S3:
        raise SystemExit("set RECAL_BUCKET (the results bucket name) or RECAL_S3 (s3://bucket/prefix) before running a round")
    spec = importlib.util.spec_from_file_location("jobs", REPO / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    workers = int(os.environ.get("RECAL_PAR", PARALLEL[dataset]))
    threads = max(1, (os.cpu_count() or 32) // workers)
    cells = wanted_cells(mod.cells(dataset) if hasattr(mod, "cells") else [CELLS[dataset]])
    lock = None if DRY else hold_round_lock()
    ensure_packages()
    ensure_core()
    if DRY and cells:
        cells, jobs = dry_trim(cells, lambda cell, budget: mod.jobs(dataset, cell, budget, threads))
    else:
        jobs = [j for cell, budget in cells for j in mod.jobs(dataset, cell, budget, threads)]
    timeout = int(os.environ.get("RECAL_JOB_TIMEOUT", 6 * 3600))
    print(f"{rnd} {dataset}: {len(jobs)} jobs" + (f", {workers} at once, {threads} threads each" if jobs else ""), flush=True)
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda j: run_job(rnd, dataset, j[0], j[1], timeout), jobs))
    if hasattr(mod, "post"):
        stopped = False
        for cell, budget in cells:
            steps = mod.post(dataset, cell, budget, max(1, (os.cpu_count() or 32) // 2)) or []
            steps = [steps] if isinstance(steps, tuple) else steps
            steps = [st for st in steps if wanted_step(st[0])]
            if DRY:
                steps = [st for i, st in enumerate(steps) if job_kind(cell, st[0]) not in {job_kind(cell, x[0]) for x in steps[:i]}]
            for step in steps:
                results.append(run_post(rnd, dataset, *step))
                if getattr(mod, "STOP_ON_FAILURE", False) and results[-1][1] not in ("ok", "skipped"):
                    stopped = True
                    break
            if stopped:
                break
    for name, status in results:
        print(f"{name}: {status}", flush=True)
    (LOGS / rnd).mkdir(parents=True, exist_ok=True)
    summary = LOGS / rnd / f"{dataset}_summary.json"
    summary.write_text(json.dumps(dict(results), indent=1))
    state = {name: working_state_report(RUNS / rnd / dataset / name) for name, _ in results}
    (LOGS / rnd / f"{dataset}_working_state.json").write_text(json.dumps({k: v for k, v in state.items() if v}, indent=1))
    sync(LOGS / rnd, f"{s3_dir(rnd, dataset)}/_logs")
    return 0 if all(s in ("ok", "skipped") for _, s in results) else 1
