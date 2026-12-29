"""u110-recal-state-laion-k: TriviaQA Zipf 0.6 K = 100 at 1% (u089 / u091 setup) with the complete state taken out of the budget.

ReCal's K = 100 job of u091-vark-r250, seeds 0-2, with only the budget changed: 1% minus the job's complete state in the u091 run
plus an 8% margin. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import state_rerun as sr

sr.make_round(globals(), "u110-recal-state-laion-k", ["u091-vark-r250"], {"triviaqa-ip-0.6_k100": 16_861_284}, 0.08)
