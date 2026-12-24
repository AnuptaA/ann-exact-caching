"""p70-rcost step: DiskANN latency and disk reads per query by deep-list length R at the cell's base node cache.

  driver.py --cell C --out D --check F --r-list R..    D/rcost.json, D/perquery.npz (simulations/approximate_hits/rcost_probe.py)

The node count and index folder come from the p01e-latency nodes_check (F), as for the DiskANN-alone point."""
import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402


def _p01e():
    path = Path(__file__).resolve().parents[1] / "p01e-latency" / "driver.py"
    spec = importlib.util.spec_from_file_location("p01e_driver", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", required=True)
    ap.add_argument("--r-list", type=int, nargs="+", required=True)
    a = ap.parse_args()
    f01 = _p01e()
    nodes = f01.node_count(a.cell, None, None)
    index, _, _ = f01.verified(a.check, nodes)
    cmd = ["taskset", "-c", common.block_spec("diskann"), sys.executable, "simulations/approximate_hits/rcost_probe.py",
           "--prep", str(f01.RES / "online" / a.cell), "--nodes", str(nodes), "--index-dir", str(index),
           "--sample-every", str(f01.SAMPLE_EVERY), "--r-list", *[str(r) for r in a.r_list], "--out", a.out]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=dict(os.environ, PYTHONPATH="."))


if __name__ == "__main__":
    main()
