"""First k_small of a k_large static search equals the k_small search at the same list size."""
import json
import sys
from pathlib import Path

import numpy as np

from simulations.approximate_hits.fresh_backend import DiskStatic

RES = Path("simulations/approximate_hits/results")


def main(out: Path) -> None:
    q = np.load(RES / "online/spacev-aker-0.6/q.npy")[:300]
    static = DiskStatic(RES / "backends/spacev10m/diskann", np.arange(10_000_000), np.int8, 4)
    rows = []
    for L in (128, 1250):
        for small, large in ((30, 180), (45, 270)):
            ids_s, d_s = static(q, small, L)
            ids_l, d_l = static(q, large, L)
            same_ids = bool((ids_s == ids_l[:, :small]).all())
            same_dist = bool(np.array_equal(d_s, d_l[:, :small]))
            rows.append({"L": L, "small": small, "large": large, "queries": len(q),
                         "ids_equal": same_ids, "dist_equal": same_dist,
                         "rows_differing": int((ids_s != ids_l[:, :small]).any(axis=1).sum())})
            print(rows[-1], flush=True)
    out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
