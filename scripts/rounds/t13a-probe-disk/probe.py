"""Read-only machine probe: free disk and memory, and the sizes of the data folders."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def run(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


info = {
    "df": run("df -h /data /tmp /dev/shm 2>&1"),
    "free": run("free -g"),
    "cpus": run("nproc"),
    "data_top": run("ls -la /data/thesis /data/thesis/datasets /data/thesis/datasets/aker 2>&1 | head -60"),
    "results_top": run("ls -la /data/thesis/simulations/approximate_hits/results 2>&1 | head -40"),
    "spacev1b": run("ls -la /data/thesis/datasets/aker/spacev1b 2>&1 | head -20"),
    "free_gb_data": round(shutil.disk_usage("/data").free / 1e9, 1),
}
(out / "probe.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
