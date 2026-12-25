"""p9zm-tq-qv-timed: p65-tq-qv-timed under a name that sorts after the p9z rounds of the timed instance (the waiter runs rounds in
name order). Waits for the QVCache settings of p9zlc (Zipf 0.99) and p9zld (Zipf 0.6), both cells at 0.3% and 3%."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

_SPEC = importlib.util.spec_from_file_location("p65_tq_qv_timed", Path(__file__).parent.parent / "p65-tq-qv-timed" / "jobs.py")
_SRC = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SRC)

RUN = "p9zm-tq-qv-timed"
_SRC.RUN = RUN
cells = _SRC.cells
jobs = _SRC.jobs
post = _SRC.post
expected = _SRC.expected
