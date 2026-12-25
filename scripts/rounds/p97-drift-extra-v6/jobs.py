"""p97-drift-extra-v6: p21-drift-extra (extra drift stream and the unservable shift) on the final-v6 preset, untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import newbudgets
import v6

v6.apply()
SRC = newbudgets.load("p21-drift-extra")
RUN = "p97-drift-extra-v6"
SRC.RUN = RUN
cells = SRC.cells
jobs = SRC.jobs
post = SRC.post
expected = SRC.expected
