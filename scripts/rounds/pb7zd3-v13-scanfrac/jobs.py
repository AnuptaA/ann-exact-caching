"""pb7zd3-v13-scanfrac: r13-scanfrac under final-v6 on the v13 core, R, max_ball_k and labels of each cell's headline round. Random 5% and 10% of the shell samples, LAION. Timed: run it
alone."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import intruder_rule
import v6wrap

RUN = "pb7zd3-v13-scanfrac"
_M = v6wrap.load("r13-scanfrac", RUN)
intruder_rule.apply()
v6wrap.export(_M, globals())
