"""t02-copy-baseline-runs: stages the files t01-list-baseline-runs listed into this round's results folder (a new folder of its
own; nothing existing is touched)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("t02_base", Path(__file__).parent.parent / "t01-list-baseline-runs" / "jobs.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.RUN = "t02-copy-baseline-runs"
base.MODE = "copy"

STOP_ON_FAILURE = base.STOP_ON_FAILURE
cells = base.cells
jobs = base.jobs
post = base.post
expected = base.expected
