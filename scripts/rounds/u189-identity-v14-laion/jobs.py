"""u189-identity-v14-laion: rerun of stored state-counted run(s) at the stored reduced budget on the v14 code; output compared with the stored one."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import identity_v14

identity_v14.export(globals(), "u189-identity-v14-laion", ['rc-diffusiondb_b0.003_s0'])
