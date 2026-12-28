"""scale-full-runs: ReCal (final-v6) on the chosen scaling cells, DiskANN labels, the full stream (no request cap), seeds 0, 1, 2.
Same cells, answers and tuning as scale-cache-runs; run with RECAL_SCALE_FULL=1."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import scale_cache_common as sc

R = sc.load("scale-cache-runs")
R.RUN = "scale-full-runs"
cells = R.cells
jobs = R.jobs
expected = R.expected
