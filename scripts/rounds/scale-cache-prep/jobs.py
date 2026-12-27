"""scale-cache-prep: the prefix preps (exact top-500 over the first N vectors of the 10M base) of the chosen sizes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import scale_cache_common as sc

P16 = sc.load("p16-scale-prep")
RUN = "scale-cache-prep"
cells = sc.cells
jobs = P16.jobs
post = P16.post
expected = P16.expected
