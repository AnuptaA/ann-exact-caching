"""p99zzs7-v13-lance-spacev: p13b-lance (LanceDB as the second backend, R = 100, max_ball_k = 50) under final-v6 on v13 for the SPACEV
cells: the ReCal runs, the timed seed-0 run per cell and the modeled report. LanceDB's own latency files stand. Untimed except the
timed seed-0 steps of p13."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

RUN = "p99zzs7-v13-lance-spacev"
globals().update(v6rounds.derive("p13b-lance", RUN, keep=lambda cell, budget: True))
