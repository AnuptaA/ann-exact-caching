"""u187b-identity-v14-lance-spacev: the stored TriviaQA LanceDB run (TQ 0.99, R100 lancepq, seed 0, stored on spacev) rerun on the v14 code; output compared."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import identity_v14

identity_v14.export(globals(), "u187b-identity-v14-lance-spacev", ["triviaqa-ip-0.99_R100_lancepq_s0"])
