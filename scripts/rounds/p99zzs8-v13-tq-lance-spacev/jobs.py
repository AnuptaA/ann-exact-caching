"""p99zzs8-v13-tq-lance-spacev: p37-tq-lance-spacev (TriviaQA on LanceDB, with its own LanceDB latency steps, run on the SPACEV
instance) under final-v6 on v13. Timed: run it with nothing else on the machine."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

RUN = "p99zzs8-v13-tq-lance-spacev"
globals().update(v6rounds.derive("p37-tq-lance-spacev", RUN, keep=lambda cell, budget: True))
