"""u188-identity-v14-medrag: rerun of stored state-counted run(s) at the stored reduced budget on the v14 code; output compared with the stored one."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import identity_v14

identity_v14.export(globals(), "u188-identity-v14-medrag", ['medrag-ip-100k_b0.001_s1', 'triviaqa-ip-0.6_b0.003_s0'])
