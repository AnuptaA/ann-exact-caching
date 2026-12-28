"""u093-vark-r250-medrag: K reruns at R = 250, max_ball_k = 200 (medrag); see vark_r250.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import vark_r250

RUN = "u093-vark-r250-medrag"
cells = vark_r250.cells
jobs = vark_r250.make_jobs(RUN)
expected = vark_r250.make_expected(RUN)
