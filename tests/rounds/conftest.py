import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("RECAL_BUCKET", "test-bucket")
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts" / "rounds"))


def pytest_configure(config):
    config.addinivalue_line("markers", "real_tuning: do not stand in for the tuned search list files")


@pytest.fixture(autouse=True)
def tuned_search_lists(request, tmp_path_factory, monkeypatch):
    """base_sets refuses to run without a tuned search list; tests that are not about it get a stand-in file."""
    if request.node.get_closest_marker("real_tuning"):
        return
    import common

    fake = tmp_path_factory.mktemp("tuning") / "tuned.json"
    fake.write_text(json.dumps({"stage1": {"ef": 64}}))
    monkeypatch.setattr(common, "tuning_input", lambda cell, budget, variant=None: str(fake))
