"""pbcd2-qvcache-retune: pbcc2-qvcache-retune under a later round name, for machines where a round sorting after pbcc2 is already published.

Same cells, steps and settings; only the round name (results folder) differs."""
import importlib.util
from pathlib import Path

RUN = "pbcd2-qvcache-retune"

spec = importlib.util.spec_from_file_location("pbcd2_base", Path(__file__).parent.parent / "pbcc2-qvcache-retune" / "jobs.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.RUN = RUN

STOP_ON_FAILURE = getattr(base, "STOP_ON_FAILURE", False)
cells = base.cells
jobs = base.jobs
post = base.post
expected = base.expected
