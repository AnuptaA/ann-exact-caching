"""Read-only: compare each backends/<cell>/diskann.npz with its sized variants (<cell>-r128, -r250, -k100 ...) on this machine.

Writes sha256, array shapes and the number of differing entries per array to --out. Nothing else is touched."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

RES = Path("simulations/approximate_hits/results/backends")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def compare_arrays(a: Path, b: Path) -> dict:
    out = {}
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        for key in sorted(set(x.files) | set(y.files)):
            if key not in x.files or key not in y.files:
                out[key] = "only in " + ("first" if key in x.files else "second")
                continue
            u, v = x[key], y[key]
            if u.shape != v.shape:
                out[key] = {"shapes": [list(u.shape), list(v.shape)]}
            else:
                out[key] = {"shape": list(u.shape), "equal": bool(np.array_equal(u, v)),
                            "differing": int((u != v).sum()) if u.dtype == v.dtype else "dtype"}
    return out


def pairs() -> list:
    dirs = sorted(p.name for p in RES.iterdir() if (p / "diskann.npz").exists())
    return [(a, b) for a in dirs for b in dirs if b.startswith(a + "-") and not b.endswith(("-lance", "-lancepq"))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"files": {d.name: {"sha256": sha256(d / "diskann.npz"), "bytes": (d / "diskann.npz").stat().st_size}
                     for d in sorted(RES.iterdir()) if (d / "diskann.npz").exists()}, "pairs": []}
    for x, y in pairs():
        same = res["files"][x]["sha256"] == res["files"][y]["sha256"]
        item = {"default": x, "sized": y, "identical_bytes": same}
        if not same:
            item["arrays"] = compare_arrays(RES / x / "diskann.npz", RES / y / "diskann.npz")
        res["pairs"].append(item)
        print(f"{x} vs {y}: identical bytes {same}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
