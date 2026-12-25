"""p9zle-headline-v13-tq: p91-headline-v6 under a new name, rerun on the v13 pin (sequential core build in final-v6). Sorts after the p9zl
rounds of the second TriviaQA instance. Same cells, seeds and budgets as p91-headline-v6, untimed."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

_SPEC = importlib.util.spec_from_file_location("p91_headline_v6", Path(__file__).parent.parent / "p91-headline-v6" / "jobs.py")
_SRC = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SRC)

RUN = "p9zle-headline-v13-tq"
_SRC.RUN = RUN
_SRC.P02.RUN = RUN
cells = _SRC.cells
jobs = _SRC.jobs
expected = _SRC.expected
