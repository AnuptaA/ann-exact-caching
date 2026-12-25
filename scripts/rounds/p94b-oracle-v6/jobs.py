"""p94b-oracle-v6: p10d-oracle (oracle arm without the damage budget) on the final-v6 preset, untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import newbudgets
import v6

v6.apply()
SRC = newbudgets.load("p10d-oracle")
RUN = "p94b-oracle-v6"
SRC.RUN = RUN
SRC.P10.RUN = RUN
cells = SRC.cells
jobs = v6.preset_v6(SRC.jobs)
expected = SRC.expected
