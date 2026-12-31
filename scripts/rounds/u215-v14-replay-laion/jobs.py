"""u215-v14-replay-laion: throughput replay of the new ReCal recordings at [('rc-diffusiondb', '0.03')] with the stored baselines"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), 'u215-v14-replay-laion', 'replay', 'laion', [('rc-diffusiondb', '0.03')], anchor_run='u214-v14-check-laion', only=('ours',))
