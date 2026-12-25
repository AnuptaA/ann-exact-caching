"""p9zj-newbudgets-v6-tq: p63-latency-newbudgets on TriviaQA under the final-v6 preset: single-client latency at 0.3% and 3%, the
equal-memory node cache (_node) and ReCal timed (_ours, R and max_ball_k from the rule). Timed, serial. Needs the tuning files of
p90-ef1-newbudgets-tq and the DiskANN-alone point (_base) of p01e-latency (default) or of p9zi-latency-v6-tq (RECAL_V6_MEASURE=1,
the second TriviaQA instance)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import tqtimed
import v6wrap

RUN = "p9zj-newbudgets-v6-tq"
MEASURE = os.environ.get("RECAL_V6_MEASURE") == "1"
BASE_RUN = "p9zi-latency-v6-tq"
_M = v6wrap.load("p63-latency-newbudgets", RUN)
P01 = _M.P01
P01.RUN = RUN
P01.ours_step = tqtimed.make_ours_step(P01)


def base_lat(dataset, cell):
    rnd = RUN if common.DRY else BASE_RUN if MEASURE else "p01e-latency"
    return common.RUNS / rnd / dataset / f"{cell}_base" / P01.DEEP_LAT


_M.base_lat = base_lat
v6wrap.export(_M, globals())
