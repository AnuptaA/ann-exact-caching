"""t13c-lance-spacev-rerun: ReCal on the SPACEV Zipf 0.6 LanceDB cells (1% and 10%) again, scored against LanceDB's answers.
Same jobs as p99zzs7-v13-lance-spacev (p13b-lance under final-v6: untimed seed 0, timed seed 0, modeled report). The earlier
SPACEV 0.6 runs read the DiskANN r128 labels because v6rounds.to_v6 swapped the backend file; here the swap points at lance.npz."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import v6rounds

RUN = "t13c-lance-spacev-rerun"


def lance_labels(cell):
    return f"{common.RES}/backends/{cell}-lance/lance.npz"


v6rounds.labels_file = lance_labels
globals().update(v6rounds.derive("p13b-lance", RUN, keep=lambda cell, budget: cell == v6rounds.CELL))
