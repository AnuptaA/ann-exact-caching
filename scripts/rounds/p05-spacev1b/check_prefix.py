"""The first 10M vectors of the fetched SPACEV1B pieces against the 10M base, value for value.

usage: check_prefix.py <pieces dir>"""
import sys
from pathlib import Path

import numpy as np

N, D = 10_000_000, 100
BLOCK = 1_000_000
BASE_10M = Path("datasets/aker/spacev-10m-f32.npy")
MARKER = Path("datasets/aker/spacev1b/PREFIX10M_OK")


def main(pieces: Path) -> None:
    header = np.fromfile(pieces / "vectors_1.bin", dtype=np.int32, count=2)
    assert header[1] == D, header
    print(f"header: {header[0]} vectors, {header[1]} dimensions")
    raw = np.memmap(pieces / "vectors_1.bin", dtype=np.int8, mode="r", offset=8, shape=(N, D))
    ten = np.load(BASE_10M, mmap_mode="r")
    assert ten.shape == (N, D), ten.shape
    for lo in range(0, N, BLOCK):
        got = np.asarray(raw[lo:lo + BLOCK]).astype(np.float32)
        if not np.array_equal(got, np.asarray(ten[lo:lo + BLOCK])):
            raise SystemExit(f"mismatch in rows {lo} to {lo + BLOCK}")
    print(f"first {N:,} vectors equal the 10M base")
    MARKER.touch()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
