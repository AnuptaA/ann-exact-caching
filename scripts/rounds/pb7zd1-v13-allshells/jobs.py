"""pb7zd1-v13-allshells: r11-allshells under final-v6 on the v13 core (sequential build). Intruder count over 30 balls and over all
shell samples, R, max_ball_k and labels of each cell's headline round, seed 0, full streams, LAION and SPACEV Zipf 0.6. Timed: run it alone."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import intruder_rule
import v6wrap

RUN = "pb7zd1-v13-allshells"
_M = v6wrap.load("r11-allshells", RUN)
intruder_rule.apply()
v6wrap.export(_M, globals())
