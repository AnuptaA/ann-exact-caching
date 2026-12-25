"""p9zzm2-tsweep-v13: p07-tsweep under the final-v6 preset (R and max_ball_k from the search-list rule, abstention restart on): target recall sweep T = 0.8, 0.85, 0.95.
Same cells, seeds, arms and tuned ef1 as p07-tsweep; new round name, existing results untouched. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6wrap

RUN = "p9zzm2-tsweep-v13"
_M = v6wrap.load("p07-tsweep", RUN)
v6wrap.export(_M, globals())
