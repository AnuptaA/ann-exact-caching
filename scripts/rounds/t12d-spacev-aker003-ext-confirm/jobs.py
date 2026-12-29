"""t12d-spacev-aker003-ext-confirm: t12b-spacev-aker003-ext-confirm under a name that sorts after its dry runs (real floor 0.89)."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("t12b_jobs", Path(__file__).parent.parent / "t12b-spacev-aker003-ext-confirm" / "jobs.py")
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
_base.RUN = "t12d-spacev-aker003-ext-confirm"

STOP_ON_FAILURE = _base.STOP_ON_FAILURE
cells = _base.cells
jobs = _base.jobs
post = _base.post
expected = _base.expected
