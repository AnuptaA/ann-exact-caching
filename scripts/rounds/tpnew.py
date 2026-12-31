"""Throughput replays at memory budgets missing from the throughput figure (0.3% and 3%; MedRAG 0.03%).

Round modules call export(); the command line has the helpers the steps run:
  tpnew.py resolve <arms_dir> <dataset> <cell> <budget> [--retime]   fetch the five arms' recordings of one point
  tpnew.py anchor <replay.json> <cell> <out>                         DiskANN-alone anchor against the stored value
  tpnew.py summary <replay.json> <cell> <budget> <out>               q/s per arm and speedup over DiskANN alone
Recordings are timed runs (every request timed); ReCal's are the state-counted ones, the baselines' the runs of the hit-rate figure."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import common

DRIVER = "scripts/rounds/p01e-latency/driver.py"
REPLAY_RUNNER = "scripts/rounds/replay_present.py"
ANCHOR_N = 10000
ANCHOR_TOL = 0.03
ALONE_QPS = {"spacev-aker-0.6": 89.459, "spacev-aker-0.99": 103.335, "rc-diffusiondb": 29.264, "triviaqa-ip-0.6": 12.203,
             "triviaqa-ip-0.99": 12.209, "medrag-ip-100k": 76.214}
DATASET = {"spacev-aker-0.6": "spacev", "spacev-aker-0.99": "spacev", "rc-diffusiondb": "laion", "triviaqa-ip-0.6": "triviaqa",
           "triviaqa-ip-0.99": "triviaqa", "medrag-ip-100k": "medrag"}
# ReCal: state-counted timed runs where state exceeds 5% of the budget, else the latency-round recording (S3 run folders)
RECAL = {
    ("spacev-aker-0.6", "0.003"): "u146-recal-state-timed-spacev/spacev/spacev-aker-0.6_b0.003_ours",
    ("spacev-aker-0.6", "0.03"): "u146-recal-state-timed-spacev/spacev/spacev-aker-0.6_b0.03_ours",
    ("spacev-aker-0.99", "0.003"): "u146-recal-state-timed-spacev/spacev/spacev-aker-0.99_b0.003_ours",
    ("spacev-aker-0.99", "0.03"): "p99zzsg-v13-latency099-newbudgets/spacev/spacev-aker-0.99_b0.03_ours",
    ("rc-diffusiondb", "0.003"): "u158-recal-state-timed-laion4/laion/rc-diffusiondb_b0.003_ours",
    ("rc-diffusiondb", "0.03"): "pa8-v6-latency/laion/rc-diffusiondb_b0.03_ours",
    ("triviaqa-ip-0.6", "0.003"): "u131-recal-state-timed-triviaqa/triviaqa/triviaqa-ip-0.6_b0.003_ours",
    ("triviaqa-ip-0.6", "0.03"): "p9zj-newbudgets-v6-tq/triviaqa/triviaqa-ip-0.6_b0.03_ours",
    ("triviaqa-ip-0.99", "0.003"): "p9zj-newbudgets-v6-tq/triviaqa/triviaqa-ip-0.99_b0.003_ours",
    ("triviaqa-ip-0.99", "0.03"): "p9zj-newbudgets-v6-tq/triviaqa/triviaqa-ip-0.99_b0.03_ours",
    ("medrag-ip-100k", "0.0003"): "u157-recal-state-timed-medrag4/medrag/medrag-ip-100k_b0.0003_ours",
    ("spacev-aker-0.99", "0.01"): "p99zzs9-v6-spacev099-latency/spacev/spacev-aker-0.99_b0.01_ours",
    ("spacev-aker-0.99", "0.1"): "p99zzs9-v6-spacev099-latency/spacev/spacev-aker-0.99_b0.1_ours",
}
_OURS_V14 = Path(__file__).with_name("tpnew_ours_v14.json")
if _OURS_V14.exists():
    RECAL.update({tuple(k.split("|")): v for k, v in json.loads(_OURS_V14.read_text()).items()})
# Aker and Proximity+: run folder of the hit-rate figure, and the hit rate it draws
BASELINE = {
    ("spacev-aker-0.6", "0.003", "aker"): ("t12d-spacev-aker003-ext-confirm/spacev/spacev-aker-0.6_b0.003_aker_ext_timed", 0.00788),
    ("spacev-aker-0.6", "0.003", "proximity"): ("p62-aker-newbudgets/spacev/spacev-aker-0.6_b0.003_prox_timed", 0.01021),
    ("spacev-aker-0.6", "0.03", "aker"): ("p62-aker-newbudgets/spacev/spacev-aker-0.6_b0.03_aker_timed", 0.05216),
    ("spacev-aker-0.6", "0.03", "proximity"): ("p62-aker-newbudgets/spacev/spacev-aker-0.6_b0.03_prox_timed", 0.05647),
    ("spacev-aker-0.99", "0.003", "aker"): ("p62-aker-newbudgets/spacev/spacev-aker-0.99_b0.003_aker_timed", 0.18179),
    ("spacev-aker-0.99", "0.003", "proximity"): ("p62-aker-newbudgets/spacev/spacev-aker-0.99_b0.003_prox_timed", 0.19286),
    ("spacev-aker-0.99", "0.03", "aker"): ("p62-aker-newbudgets/spacev/spacev-aker-0.99_b0.03_aker_timed", 0.38246),
    ("spacev-aker-0.99", "0.03", "proximity"): ("p62-aker-newbudgets/spacev/spacev-aker-0.99_b0.03_prox_timed", 0.36541),
    ("rc-diffusiondb", "0.003", "aker"): ("p16c-aker-timed/laion/rc-diffusiondb_b0.003_aker_timed", 0.0407),
    ("rc-diffusiondb", "0.003", "proximity"): ("p16c-aker-timed/laion/rc-diffusiondb_b0.003_prox_timed", 0.04081),
    ("rc-diffusiondb", "0.03", "aker"): ("pbc7b-aker-budget-rerun/laion/rc-diffusiondb_b0.03_rerun_timed", 0.21201),
    ("rc-diffusiondb", "0.03", "proximity"): ("p16c-aker-timed/laion/rc-diffusiondb_b0.03_prox_timed", 0.22711),
    ("triviaqa-ip-0.6", "0.003", "aker"): ("p62-aker-newbudgets/triviaqa/triviaqa-ip-0.6_b0.003_aker_timed", 0.02809),
    ("triviaqa-ip-0.6", "0.003", "proximity"): ("p62-aker-newbudgets/triviaqa/triviaqa-ip-0.6_b0.003_prox_timed", 0.02827),
    ("triviaqa-ip-0.6", "0.03", "aker"): ("pbc7b-aker-budget-rerun/triviaqa/triviaqa-ip-0.6_b0.03_rerun_timed", 0.20737),
    ("triviaqa-ip-0.6", "0.03", "proximity"): ("p62-aker-newbudgets/triviaqa/triviaqa-ip-0.6_b0.03_prox_timed", 0.21222),
    ("triviaqa-ip-0.99", "0.003", "aker"): ("p62-aker-newbudgets/triviaqa/triviaqa-ip-0.99_b0.003_aker_timed", 0.31089),
    ("triviaqa-ip-0.99", "0.003", "proximity"): ("p62-aker-newbudgets/triviaqa/triviaqa-ip-0.99_b0.003_prox_timed", 0.3083),
    ("triviaqa-ip-0.99", "0.03", "aker"): ("pbc7b-aker-budget-rerun/triviaqa/triviaqa-ip-0.99_b0.03_rerun_timed", 0.5932),
    ("triviaqa-ip-0.99", "0.03", "proximity"): ("pbc7b-aker-budget-rerun/triviaqa/triviaqa-ip-0.99_b0.03_rerun_timed/prox", 0.59845),
    ("spacev-aker-0.99", "0.01", "aker"): ("p16c-aker-timed/spacev/spacev-aker-0.99_b0.01_aker_timed", 0.27782),
    ("spacev-aker-0.99", "0.01", "proximity"): ("p16c-aker-timed/spacev/spacev-aker-0.99_b0.01_prox_timed", 0.28064),
    ("spacev-aker-0.99", "0.1", "aker"): ("p16c-aker-timed/spacev/spacev-aker-0.99_b0.1_aker_timed", 0.47263),
    ("spacev-aker-0.99", "0.1", "proximity"): ("p16c-aker-timed/spacev/spacev-aker-0.99_b0.1_prox_timed", 0.45379),
    ("medrag-ip-100k", "0.0003", "aker"): ("p24-aker-timed/medrag/medrag-ip-100k_b0.0003_aker_timed", 0.0006),
    ("medrag-ip-100k", "0.0003", "proximity"): ("p24-aker-timed/medrag/medrag-ip-100k_b0.0003_prox_timed", 0.0005),
}
# QVCache hit rate the figure draws (no entry: no setting)
QV_HIT = {("spacev-aker-0.6", "0.003"): 0.00265, ("spacev-aker-0.6", "0.03"): 0.02318, ("spacev-aker-0.99", "0.003"): 0.12145,
          ("spacev-aker-0.99", "0.03"): 0.31481, ("rc-diffusiondb", "0.003"): 0.02286, ("rc-diffusiondb", "0.03"): 0.14585,
          ("triviaqa-ip-0.6", "0.003"): 0.01209, ("triviaqa-ip-0.6", "0.03"): 0.12968, ("triviaqa-ip-0.99", "0.003"): 0.16901,
          ("triviaqa-ip-0.99", "0.03"): 0.58472, ("spacev-aker-0.99", "0.01"): None, ("spacev-aker-0.99", "0.1"): None}
# Existing 1% and 10% QVCache points: the timed file of this setting, any hit rate
QV_SETTING = {("spacev-aker-0.99", "0.01"): "D0.0375_m2_p0.9_r16x8_c20000", ("spacev-aker-0.99", "0.1"): "D1_m2_p0.5_r16x8_L256"}
# Existing 1% and 10% points use the p01e node check, which lists those budgets
CHECK_RUN = {("spacev-aker-0.99", "0.01"): "p01e-latency", ("spacev-aker-0.99", "0.1"): "p01e-latency"}
HIT_TOL = 0.003
ARMS = ("ours", "aker", "proximity", "qvcache")


def arm_order(cell: str, budget: str) -> list[str]:
    """ReCal first, then the baselines by the hit rate the figure draws, best first."""
    hits = {"aker": BASELINE[(cell, budget, "aker")][1], "proximity": BASELINE[(cell, budget, "proximity")][1]}
    if (cell, budget) in QV_HIT:
        hits["qvcache"] = QV_HIT[(cell, budget)] or 0.0
    return ["ours"] + sorted(hits, key=lambda a: -hits[a])


def s3_copy(rel: str, dest: Path) -> bool:
    base = f"s3://{common.BUCKET}/runs/final"      # always the real results, also in a dry run
    done = subprocess.run(["aws", "s3", "cp", f"{base}/{rel}", str(dest), "--only-show-errors"], capture_output=True)
    return done.returncode == 0


def recording_hit(path: Path):
    """Hit rate of a timed recording: the timing record's, or the run's own (QVCache files), or the mean of the per-request hits."""
    rec = json.loads(path.read_text())
    timing = rec.get("timing") or {}
    if timing.get("hit_rate_timed") is not None:
        return timing["hit_rate_timed"]
    if rec.get("hit_rate") is not None:
        return rec["hit_rate"]
    hits = timing.get("hit")
    return sum(hits) / len(hits) if hits else None


def fetch_baseline(cell: str, budget: str, mode: str, dest: Path) -> str | None:
    folder, want = BASELINE[(cell, budget, mode)]
    sub = "prox" if mode == "proximity" else "aker"
    for name in ("out/aker.json", "aker.json", f"{sub}/out/aker.json", f"{sub}/aker.json"):
        if s3_copy(f"{folder}/{name}", dest):
            hit = recording_hit(dest)
            if hit is not None and abs(hit - want) <= HIT_TOL:
                return f"{folder}/{name}"
            print(f"{mode}: {folder}/{name} hit {hit} differs from the figure's {want}", flush=True)
            dest.unlink(missing_ok=True)
    return None


def qv_recording(cell: str, budget: str, dest: Path, retime: bool) -> str | None:
    """Timed file of the figure's QVCache setting from this machine's results folders (any qvcache_det_diskann* folder whose timed
    hit rate matches the figure's); re-timed from a folder whose final.json matches when absent and retime is set."""
    import qv_retime
    want = QV_HIT[(cell, budget)]
    setting = QV_SETTING.get((cell, budget), "*")
    res_root = qv_retime.RES
    for folder in sorted(res_root.glob(f"qvcache_det_diskann*/{cell}/b{budget}")):
        for timed in sorted((folder / "runs").glob(f"timed_{setting}.json")):
            hit = recording_hit(timed)
            if hit is not None and (want is None or abs(hit - want) <= HIT_TOL):
                shutil.copy(timed, dest)
                return f"{folder.relative_to(res_root)}/runs/{timed.name}"
    print(f"qvcache: no timed file of {cell} b{budget} with hit {want} in {res_root}", flush=True)
    found = qv_from_s3(cell, budget, dest)
    if found is not None or not retime or want is None:
        return found
    for res in sorted(p.name for p in res_root.glob("qvcache_det_diskann*")):
        final = res_root / res / cell / f"b{budget}" / "final.json"
        if final.exists() and abs(json.loads(final.read_text()).get("hit_rate", [-1])[0] - want) <= HIT_TOL:
            cmd = [common.PY, "scripts/rounds/qv_retime.py", "--cell", cell, "--budget", budget, "--dest", "qvcache_det_diskann_tpnew",
                   "--out", str(dest), "--source-res", res]
            if subprocess.run(cmd, env=dict(os.environ, PYTHONPATH=".")).returncode == 0 and dest.exists():
                hit = recording_hit(dest)
                if hit is not None and abs(hit - want) <= HIT_TOL:
                    return f"retimed from {res}"
    return None


def qv_from_s3(cell: str, budget: str, dest: Path) -> str | None:
    """Timed QVCache recording kept in S3 (runs/final/qvcache-timed) whose setting or hit rate is the figure's."""
    import fnmatch
    want = QV_HIT[(cell, budget)]
    pattern = f"timed_{QV_SETTING.get((cell, budget), '*')}.json"
    folder = f"qvcache-timed/{DATASET[cell]}/{cell}_b{budget}"
    listing = subprocess.run(["aws", "s3", "ls", f"s3://{common.BUCKET}/runs/final/{folder}/"], capture_output=True, text=True)
    names = [line.split()[-1] for line in listing.stdout.splitlines() if line.strip()]
    for name in sorted(n for n in names if fnmatch.fnmatch(n, pattern)):
        if s3_copy(f"{folder}/{name}", dest):
            hit = recording_hit(dest)
            if hit is not None and (want is None or abs(hit - want) <= HIT_TOL):
                return f"{folder}/{name}"
            dest.unlink(missing_ok=True)
    return None


def resolve(arms_dir: Path, cell: str, budget: str, retime: bool) -> int:
    arms_dir.mkdir(parents=True, exist_ok=True)
    found, missing = {}, []
    src = RECAL[(cell, budget)]
    found["ours"] = src if s3_copy(f"{src}/ogreedy.json", arms_dir / "ours.json") else None
    for mode in ("aker", "proximity"):
        found[mode] = fetch_baseline(cell, budget, mode, arms_dir / f"{mode}.json")
    if (cell, budget) in QV_HIT:
        found["qvcache"] = qv_recording(cell, budget, arms_dir / "qvcache.json", retime)
    missing = [arm for arm, where in found.items() if where is None]
    record = {"cell": cell, "budget": budget, "found": found, "missing": missing}
    # arms.json is the step's marker: only a complete (or QVCache-only, no retime) result may leave it behind
    ok = not missing or (not retime and missing == ["qvcache"])
    (arms_dir / ("arms.json" if ok else "arms_missing.json")).write_text(json.dumps(record, indent=1))
    if ok:
        (arms_dir / "arms_missing.json").unlink(missing_ok=True)
    print(json.dumps(found, indent=1), flush=True)
    if missing:
        print(f"MISSING: {missing}", flush=True)
    return 1 if missing and (retime or any(a != "qvcache" for a in missing)) else 0


def anchor(replay: Path, cell: str, out: Path) -> int:
    arms = json.loads(replay.read_text())
    new = next(a["qps"] for a in arms if a["arm"] == "none")
    stored = ALONE_QPS[cell]
    ratio = new / stored
    result = {"cell": cell, "new_qps": new, "stored_qps": stored, "ratio": ratio, "within_3pct": abs(ratio - 1) <= ANCHOR_TOL,
              "reuse_stored": abs(ratio - 1) <= ANCHOR_TOL}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"ANCHOR: {cell} new {new:.3f} q/s stored {stored:.3f} ratio {ratio:.4f} {'reuse' if result['reuse_stored'] else 'REPLAY'}")
    return 0


def mb(arm: dict, divisor):
    gb = arm.get("io", {}).get("device_gb")
    return None if gb is None or not divisor else gb * 1000 / divisor


def summary(replay: Path, cell: str, budget: str, out: Path) -> int:
    arms = [a for a in json.loads(replay.read_text()) if a["arm"] == "none" or a["arm"].endswith(f"@{budget}")]
    alone = next((a["qps"] for a in arms if a["arm"] == "none"), None)
    base = alone if alone is not None else ALONE_QPS[cell]
    rows = {a["arm"]: {"qps": a["qps"], "hit_rate": a["hit_rate"], "wall_min": a["wall_s"] / 60, "speedup": a["qps"] / base,
                       "audits": a.get("audits"), "nodes": a.get("nodes"), "mb_per_request": mb(a, a.get("n")),
                       "read_mb_s": mb(a, a["wall_s"])} for a in arms if a["arm"] != "none"}
    node = next((r for k, r in rows.items() if k.startswith("node")), None)
    result = {"cell": cell, "budget": budget, "alone_qps": base, "alone_source": "this replay" if alone is not None else "stored",
              "arms": rows, "recal_behind": [k for k, r in rows.items() if not k.startswith("ours") and r["qps"] > rows["ours@" + budget]["qps"]]
              if f"ours@{budget}" in rows else None, "node_qps": node["qps"] if node else None}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    for k, r in rows.items():
        print(f"REPLAY: {cell} {budget} {k} {r['qps']:.3f} q/s speedup {r['speedup']:.3f} hit {r['hit_rate']:.4f} {r['wall_min']:.1f} min")
    if result["recal_behind"]:
        print(f"WAKE: BEHIND {cell} {budget}: ReCal {rows['ours@' + budget]['qps']:.3f} q/s, ahead of it {result['recal_behind']}")
    return 0


def drv_cmd(args: list) -> str:
    return f"{common.PY} {DRIVER} " + " ".join(str(a) for a in args)


def root(run: str, dataset: str) -> Path:
    return common.RUNS / run / dataset


def check_step(run: str, dataset: str, cell: str, budgets: list[str]):
    out = root(run, dataset) / f"{cell}_nodes_check" / "nodes_check.json"
    args = ["check", "--cell", cell, "--out", out, "--budget-list", *budgets]
    return (f"{cell}_nodes_check", drv_cmd(args), str(out), [])


def export(ns: dict, run: str, kind: str, dataset: str, points: list[tuple[str, str]], anchor_run: str | None = None,
           with_none: bool = False, only: tuple[str, ...] | None = None, single: bool = False,
           check_budgets: list[str] | None = None) -> None:
    """Define the round functions in ns. kind: 'anchor' (points: one entry per cell, budgets of the cell's node check come from
    BUDGETS_OF, or check_budgets), 'check' (only the node check of check_budgets) or 'replay' (points: (cell, budget) in run order). single: one replay command with one DiskANN-alone
    arm and every point's arms of the cell (one backend open for the arms, one per node arm)."""
    budgets_of = {}
    for cell, budget in points:
        budgets_of.setdefault(cell, []).append(budget)
    if kind in ("anchor", "check"):
        for cell in budgets_of:
            budgets_of[cell] = check_budgets or sorted({b for (c, b) in RECAL if c == cell})

    def cells(ds):
        return [(cell, float(b)) for cell, b in (points[:1] if single else points)] if ds == dataset else []

    def jobs(ds, cell, budget, threads):
        return []

    def check_path(cell, b=None):
        base = run if kind == "anchor" or common.DRY or anchor_run is None else anchor_run
        if (cell, b) in CHECK_RUN and not common.DRY:
            earlier = root(CHECK_RUN[(cell, b)], dataset) / f"{cell}_nodes_check" / "nodes_check.json"
            if earlier.exists():
                return earlier
        return root(base, dataset) / f"{cell}_nodes_check" / "nodes_check.json"

    def single_steps(r, cell):
        steps, arms = [], ["none"]
        retime = "" if only else " --retime"
        for bb in budgets_of[cell]:
            arms_dir = r / f"{cell}_b{bb}_arms"
            steps.append((f"{cell}_b{bb}_arms", f"{common.PY} scripts/rounds/tpnew.py resolve {arms_dir} {dataset} {cell} {bb}{retime}",
                          str(arms_dir / "arms.json"), []))
            for arm in arm_order(cell, bb):
                if arm == "ours" or (cell, bb) in QV_HIT or arm != "qvcache":
                    arms.append(f"{'ours@' + bb if arm == 'ours' else arm + '@' + bb}={arms_dir / (arm + '.json')}")
        out = r / f"{cell}_replay" / "replay.json"
        args = ["replay", "--cell", cell, "--out", out, "--check", check_path(cell, budgets_of[cell][0])]
        for bb in budgets_of[cell]:
            args += ["--node-budget", bb]
        for a in arms:
            args += ["--arm", a]
        steps.append((f"{cell}_replay", f"{common.PY} {REPLAY_RUNNER} {drv_cmd(args)}", str(out), []))
        for bb in budgets_of[cell]:
            summ = r / f"{cell}_b{bb}_summary" / "summary.json"
            steps.append((f"{cell}_b{bb}_summary", f"{common.PY} scripts/rounds/tpnew.py summary {out} {cell} {bb} {summ}", str(summ), []))
        return steps

    def post(ds, cell, budget, threads):
        b = f"{budget:g}"
        r = root(run, dataset)
        if kind == "check":
            return [check_step(run, dataset, cell, budgets_of[cell])]
        if single:
            return single_steps(r, cell)
        if kind == "anchor":
            n = 1000 if common.DRY else ANCHOR_N
            out = r / f"{cell}_anchor" / "replay.json"
            args = ["replay", "--cell", cell, "--out", out, "--check", check_path(cell), "--arm", "none", "--n", n]
            steps = [check_step(run, dataset, cell, budgets_of[cell]),
                     (f"{cell}_anchor", f"{common.PY} {REPLAY_RUNNER} {drv_cmd(args)}", str(out), []),
                     (f"{cell}_anchor_report", f"{common.PY} scripts/rounds/tpnew.py anchor {out} {cell} {r / f'{cell}_anchor_report' / 'anchor.json'}",
                      str(r / f"{cell}_anchor_report" / "anchor.json"), [])]
            for bb in budgets_of[cell]:
                arms_dir = r / f"{cell}_b{bb}_arms"
                steps.append((f"{cell}_b{bb}_arms", f"{common.PY} scripts/rounds/tpnew.py resolve {arms_dir} {dataset} {cell} {bb}",
                              str(arms_dir / "arms.json"), []))
            return steps
        steps = []
        if common.DRY:
            steps.append(check_step(run, dataset, cell, budgets_of[cell]))
        arms_dir = r / f"{cell}_b{b}_arms"
        retime = "" if common.DRY or only else " --retime"
        steps.append((f"{cell}_b{b}_arms", f"{common.PY} scripts/rounds/tpnew.py resolve {arms_dir} {dataset} {cell} {b}{retime}",
                      str(arms_dir / "arms.json"), []))
        arms = (["none"] if with_none else [])
        for arm in (only or arm_order(cell, b)):
            if only or arm == "ours" or (cell, b) in QV_HIT or arm != "qvcache":
                arms.append(f"{'ours@' + b if arm == 'ours' else arm + '@' + b}={arms_dir / (arm + '.json')}")
        out = r / f"{cell}_b{b}_replay" / "replay.json"
        args = ["replay", "--cell", cell, "--out", out, "--check", check_path(cell, b)]
        if not only:
            args += ["--node-budget", b]
        for a in arms:
            args += ["--arm", a]
        steps.append((f"{cell}_b{b}_replay", f"{common.PY} {REPLAY_RUNNER} {drv_cmd(args)}", str(out), []))
        steps.append((f"{cell}_b{b}_summary", f"{common.PY} scripts/rounds/tpnew.py summary {out} {cell} {b} {r / f'{cell}_b{b}_summary' / 'summary.json'}",
                      str(r / f"{cell}_b{b}_summary" / "summary.json"), []))
        return steps

    def expected(ds, cell, budget):
        b = f"{budget:g}"
        if kind == "check":
            return [f"{cell}_nodes_check/nodes_check.json"]
        if kind == "anchor":
            return [f"{cell}_nodes_check/nodes_check.json", f"{cell}_anchor/replay.json", f"{cell}_anchor_report/anchor.json"] + [
                f"{cell}_b{bb}_arms/arms.json" for bb in budgets_of[cell]]
        if single:
            return ([f"{cell}_b{bb}_arms/arms.json" for bb in budgets_of[cell]] + [f"{cell}_replay/replay.json"]
                    + [f"{cell}_b{bb}_summary/summary.json" for bb in budgets_of[cell]])
        return [f"{cell}_b{b}_arms/arms.json", f"{cell}_b{b}_replay/replay.json", f"{cell}_b{b}_summary/summary.json"]

    ns.update(RUN=run, STOP_ON_FAILURE=kind in ("anchor", "check"), cells=cells, jobs=jobs, post=post, expected=expected)


def main(argv: list[str]) -> int:
    cmd = argv[0]
    if cmd == "resolve":
        return resolve(Path(argv[1]), argv[3], argv[4], "--retime" in argv)
    if cmd == "anchor":
        return anchor(Path(argv[1]), argv[2], Path(argv[3]))
    if cmd == "summary":
        return summary(Path(argv[1]), argv[2], argv[3], Path(argv[4]))
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
