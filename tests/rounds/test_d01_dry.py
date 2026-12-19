import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "scripts" / "rounds"


def test_dry_round_covers_every_phase_round():
    text = (ROOT / "d01-dry" / "spacev.sh").read_text()
    rounds = re.search(r'ROUNDS="([^"]+)"', text).group(1).split()
    for r in rounds:
        assert (ROOT / r / "jobs.py").exists(), r
    phase = {p.name for p in ROOT.iterdir() if re.match(r"f0[1-7]", p.name)}
    assert phase == set(rounds)
    assert "RECAL_DRY=1" in text and "/data/runs/dry" in text


def test_dry_scripts_differ_only_by_dataset():
    base = (ROOT / "d01-dry" / "spacev.sh").read_text()
    for d in ("triviaqa", "laion", "medrag"):
        assert (ROOT / "d01-dry" / f"{d}.sh").read_text() == base.replace("spacev", d)
