"""u201b-speedcheck-v14-triviaqa2-retry: cache-path speed check on triviaqa2: the stored timed ReCal run triviaqa-ip-0.99_b0.003_ours rerun with its stored command; timing compared."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import speed_check_v14

speed_check_v14.export(globals(), "u201b-speedcheck-v14-triviaqa2-retry", "triviaqa-ip-0.99_b0.003_ours")
