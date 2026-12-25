"""p95-sensitivity-v6: p20-sensitivity on the final-v6 preset, untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import newbudgets
import v6

v6.apply()
SRC = newbudgets.load("p20-sensitivity")
RUN = "p95-sensitivity-v6"
SRC.RUN = RUN
cells = SRC.cells
jobs = v6.preset_v6(SRC.jobs)
expected = SRC.expected
