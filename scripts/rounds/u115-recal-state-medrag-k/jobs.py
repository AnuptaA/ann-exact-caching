"""u115-recal-state-medrag-k: MedRAG K = 100 at 0.1% (u093 setup) with the complete state taken out of the budget.

ReCal's K = 100 job of u093-vark-r250-medrag, seeds 0-2, with only the budget changed: 0.1% minus the job's complete state in the
u093 run plus a 10% margin. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import state_rerun as sr

sr.make_round(globals(), "u115-recal-state-medrag-k", ["u093-vark-r250-medrag"], {"medrag-ip-100k_k100": 10_924_472}, 0.10)
