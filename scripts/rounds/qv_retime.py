"""Re-time a QVCache cell's final setting into a fresh results folder (the earlier timed file is kept).

Copies final.json, cell.json, stream.npy, top.npy and the full-stream run of the final setting from the folder that holds the cell's earlier timed
result into a new QV_RES folder, runs qv_det_final.py --timed there, and copies the timed file to --out. A cell with no final
setting (none meeting the floor, or infeasible) writes a no-setting note and succeeds."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

RES = Path("simulations/approximate_hits/results")
SOURCES = ("qvcache_det_diskann_pbcc2", "qvcache_det_diskann")


def source_dir(cell: str, budget: str, sources) -> tuple[str, Path, str] | None:
    found = []
    for res in sources:
        folder = RES / res / cell / f"b{budget}"
        final = folder / "final.json"
        if not final.exists() or (folder / "infeasible.json").exists():
            continue
        setting = json.loads(final.read_text())["setting"]
        found.append((res, folder, setting, (folder / "runs" / f"timed_{setting}.json").exists()))
    found.sort(key=lambda x: not x[3])
    return found[0][:3] if found else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--budget", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpuset", default="2,3,18,19")
    ap.add_argument("--source-res", default=None, help="take the setting only from this results folder")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    src = source_dir(a.cell, a.budget, (a.source_res,) if a.source_res else SOURCES)
    if src is None:
        out.write_text(json.dumps({"no_setting": True}))
        print(f"{a.cell} b{a.budget}: no QVCache setting; nothing timed")
        return 0
    res, folder, setting = src
    dest = RES / a.dest / a.cell / f"b{a.budget}"
    (dest / "runs").mkdir(parents=True, exist_ok=True)
    for name in ("final.json", "cell.json", "stream.npy", "top.npy"):
        if (folder / name).exists():
            shutil.copy(folder / name, dest / name)
    shutil.copy(folder / "runs" / f"full_{setting}.json", dest / "runs" / f"full_{setting}.json")
    env = dict(os.environ, QV_DIR=os.environ.get("QV_DIR", str(Path.home() / "third_party" / "qvcache-det")),
               QV_RES=a.dest, QV_PCA_SAMPLE_RATE="10", QV_PREFIX_Q="40000", QV_CPUSET=a.cpuset)
    cmd = [sys.executable, "simulations/approximate_hits/qv_det_final.py", f"{a.cell}:{a.budget}", "--workers", "1", "--timed",
           "--tol", "0.01", "--prefix", "_q40000"]
    print(f"source {res} setting {setting}: {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, env=env).returncode
    timed = dest / "runs" / f"timed_{setting}.json"
    log = dest / "runs" / f"timed_{setting}.log"
    if not timed.exists() and log.exists():
        print("".join(log.read_text().splitlines(keepends=True)[-40:]), flush=True)
    if rc == 0 and timed.exists():
        shutil.copy(timed, out)
        shutil.copy(dest / "final.json", out.parent / "final.json")
    return rc if rc else (0 if timed.exists() else 1)


if __name__ == "__main__":
    sys.exit(main())
