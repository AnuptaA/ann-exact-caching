"""u198b-speedcheck-v14-medrag-retry: cache-path speed check on medrag: the stored timed ReCal run medrag-ip-100k_b0.003_ours rerun with its stored command; timing compared."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import speed_check_v14

speed_check_v14.export(globals(), "u198b-speedcheck-v14-medrag-retry", "medrag-ip-100k_b0.003_ours")
