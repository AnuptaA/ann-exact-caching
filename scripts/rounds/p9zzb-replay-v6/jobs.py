"""p9zzb-replay-v6: p06b-replay with ReCal's recording of p9zza-latency-v6: one replay per cell with every arm in one backend start
(none, ours@<b>, aker, proximity, qvcache at the replay budgets). The baselines' timed recordings are the ones p06b-replay used and
the node check is p01e-latency's; only ours changes. Timed, after p9zza-latency-v6 (it needs its recordings). MedRAG only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import v6wrap

RUN = "p9zzb-replay-v6"
LATENCY_RUN = "p9zza-latency-v6"
_M = v6wrap.load("p06b-replay", RUN)
_F01 = _M.F01
_F01.RUN = LATENCY_RUN
_F01_CHECK_PATH = _F01.check_path


def check_path(dataset, cell):
    if common.DRY:
        return _F01_CHECK_PATH(dataset, cell)
    return common.RUNS / "p01e-latency" / dataset / f"{cell}_nodes_check" / "nodes_check.json"


_F01.check_path = check_path
v6wrap.export(_M, globals())
