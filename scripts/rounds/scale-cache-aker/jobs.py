"""scale-cache-aker: Aker and Proximity+ tuned on the chosen scaling cells (DiskANN labels, first 40,000 requests), as
p18b-scale-aker does with the exact labels."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import scale_cache_common as sc

P18B = sc.load("p18b-scale-aker")
RUN = "scale-cache-aker"
cells = sc.cells
jobs = P18B.jobs
post = P18B.post
expected = P18B.expected
