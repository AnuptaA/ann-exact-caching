"""p92-tsweep-v6: p07-tsweep on the final-v6 preset (R and max_ball_k from the rule), untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import newbudgets
import v6

v6.apply()
SRC = newbudgets.load("p07-tsweep")
RUN = "p92-tsweep-v6"
SRC.RUN = RUN
cells = SRC.cells
jobs = v6.preset_v6(SRC.jobs)
expected = SRC.expected
