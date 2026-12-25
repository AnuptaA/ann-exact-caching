"""p98za-headline-v6: p02-headline under the final-v6 preset (R and max_ball_k from the search-list rule, abstention restart on): headline (hit rate, recall of hits, 3 seeds at the decision budget, seed 0 elsewhere).
Same cells, seeds, arms and tuned ef1 as p02-headline; new round name, existing results untouched. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6wrap

RUN = "p98za-headline-v6"
_M = v6wrap.load("p02-headline", RUN)
v6wrap.export(_M, globals())
