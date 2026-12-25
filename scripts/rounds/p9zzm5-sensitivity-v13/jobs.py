"""p9zzm5-sensitivity-v13: p20-sensitivity under the final-v6 preset (R and max_ball_k from the search-list rule, abstention restart on): constants sensitivity.
Same cells, seeds, arms and tuned ef1 as p20-sensitivity; new round name, existing results untouched. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6wrap

RUN = "p9zzm5-sensitivity-v13"
_M = v6wrap.load("p20-sensitivity", RUN)
v6wrap.export(_M, globals())
