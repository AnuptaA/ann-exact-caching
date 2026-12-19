"""Rows of each cell's k = 100 DiskANN answers with repeated or missing ids (diagnostic for the d02-dry state step)."""
import sys
from pathlib import Path

import numpy as np

res = Path("simulations/approximate_hits/results/backends")
for npz in sorted(res.glob("*-k100/diskann.npz")):
    z = np.load(npz)
    for key in z.files:
        if not key.startswith("answer"):
            continue
        a = z[key]
        s = np.sort(a, axis=1)
        repeats = (s[:, 1:] == s[:, :-1]).sum(axis=1)
        print(f"{npz.parent.name} {key} shape {a.shape} rows_with_repeats {int((repeats > 0).sum())} "
              f"max_repeats {int(repeats.max())} rows_with_missing {int((a < 0).any(axis=1).sum())}")
sys.exit(0)
