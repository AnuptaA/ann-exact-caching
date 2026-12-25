"""p98zcm-dry-nondet and p98zcn-nondet: reproducibility check on one MedRAG cell."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent.parent
os.environ["RECAL_REPO"] = str(REPO)

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")
sys.path.insert(0, str(REPO / "scripts" / "rounds"))


def test_round_files():
    for rnd in ("p98zcm-dry-nondet", "p98zcn-nondet"):
        assert (REPO / "scripts" / "rounds" / rnd / "BRANCH").read_text().strip() == "recal"
    assert "export PYTHONHASHSEED=0" in (REPO / "scripts/rounds/p98zcn-nondet/medrag.sh").read_text()
    assert "export PYTHONHASHSEED=0" in (REPO / "scripts/rounds/p98zcm-dry-nondet/medrag.sh").read_text()


def test_names_sort_between_p98zc_and_p98zd():
    assert "p98zc-vark-v6" < "p98zcm-dry-nondet" < "p98zcn-nondet" < "p98zd-ablations-v6"


def test_sequential_build_round():
    d = REPO / "scripts" / "rounds" / "p98zcq-nondet-seq"
    assert (d / "BRANCH").read_text().strip() == "recal"
    assert "export PYTHONHASHSEED=0 CORE_SEQ_BUILD=1" in (d / "medrag.sh").read_text()
    assert "p98zcn-nondet" < "p98zcq-nondet-seq" < "p98zd-ablations-v6"
