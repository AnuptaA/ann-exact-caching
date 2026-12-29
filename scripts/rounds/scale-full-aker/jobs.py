"""scale-full-aker: Aker and Proximity+ tuned and scored on the chosen scaling cells, DiskANN labels, as in the headline grid:
stage 1 on the 40,000-request prefix, final runs on the full stream with the first fifth as warm-up (RECAL_SCALE_FULL=1)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import scale_cache_common as sc

P18B = sc.load("p18b-scale-aker")
cells = sc.cells
jobs = P18B.jobs
post = P18B.post
expected = P18B.expected
