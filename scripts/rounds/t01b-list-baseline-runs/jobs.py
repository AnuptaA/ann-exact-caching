"""t01b-list-baseline-runs: t01-list-baseline-runs with the single-client timing files (timed_*.json) included in the list."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("t01b_base", Path(__file__).parent.parent / "t01-list-baseline-runs" / "jobs.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.RUN = "t01b-list-baseline-runs"

STOP_ON_FAILURE = base.STOP_ON_FAILURE
cells = base.cells
jobs = base.jobs
post = base.post
expected = base.expected
