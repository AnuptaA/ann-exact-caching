"""pb7-v13-lance: p13-lance under the final-v6 preset (abstention restart, sequential graph builds), LAION only. R = 100 and
max_ball_k = 50 stay (the Lance backend keeps the legacy pair). Untimed seed-0 runs at 1% and 10%, then the timed seed-0 run and the report."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

globals().update(v6rounds.derive("p13-lance", "pb7-v13-lance", keep=lambda cell, budget: True))
