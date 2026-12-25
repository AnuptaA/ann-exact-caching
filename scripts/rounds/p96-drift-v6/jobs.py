"""p96-drift-v6: p12-drift on the final-v6 preset (TriviaQA Zipf 0.6 shift; baselines come from p03-aker), untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import newbudgets
import v6

v6.apply()
SRC = newbudgets.load("p12-drift")
RUN = "p96-drift-v6"
SRC.RUN = RUN
cells = SRC.cells
jobs = v6.preset_v6(SRC.jobs)
post = SRC.post
expected = SRC.expected
