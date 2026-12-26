"""pb7zd2-v13-indexed: r12-indexed under final-v6 on the v13 core, R, max_ball_k and labels of each cell's headline round. Partitioned (IVF) shell index, same count as all shells; the
run logs the share of shell samples a lookup scans (shell_index.scan_share). Timed: run it alone."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import intruder_rule
import v6wrap

RUN = "pb7zd2-v13-indexed"
_M = v6wrap.load("r12-indexed", RUN)
intruder_rule.apply()
v6wrap.export(_M, globals())
