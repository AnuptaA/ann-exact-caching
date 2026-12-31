"""u199-speedcheck-v14-laion: cache-path speed check on laion: the stored timed ReCal run rc-diffusiondb_b0.01_ours rerun with its stored command; timing compared."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import speed_check_v14

speed_check_v14.export(globals(), "u199-speedcheck-v14-laion", "rc-diffusiondb_b0.01_ours")
