"""u123-recal-state-medrag-drift2: second pass of the MedRAG stationary oracle lines of u103-recal-state-medrag-drift.

Seed 2 of oracleA ended 65,672 B over M and seed 2 of oracleB 35,405 B over. Both lines are rerun for seeds 0-2 with the u103
budget lowered by the largest excess plus 0.5% of M. The subtracted amount below is M minus that budget (no extra margin)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import state_rerun as sr

sr.make_round(globals(), "u123-recal-state-medrag-drift2", ["p9zzm6-drift-v13"], {
    "medrag-ip-100k_oracleA": 2_000_811,
    "medrag-ip-100k_oracleB": 1_583_661,
}, 0.0)
