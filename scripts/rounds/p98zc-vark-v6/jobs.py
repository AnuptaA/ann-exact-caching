"""p98zc-vark-v6: p09-vark under the final-v6 preset (R and max_ball_k from the search-list rule, abstention restart on): K sweep.
Same cells, seeds, arms and tuned ef1 as p09-vark; new round name, existing results untouched. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6wrap

RUN = "p98zc-vark-v6"
_M = v6wrap.load("p09-vark", RUN)
v6wrap.export(_M, globals())
