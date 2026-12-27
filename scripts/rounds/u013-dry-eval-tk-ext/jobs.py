"""u013-dry-eval-tk-ext: eval-tk extended confirm, a few batches per cell (see scripts/rounds/tk_ext.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tk_ext

RUN = "u013-dry-eval-tk-ext"
STOP_ON_FAILURE = False
cells, jobs, post, expected = tk_ext.hooks(RUN, dry=True)
