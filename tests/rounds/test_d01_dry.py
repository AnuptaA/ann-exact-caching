from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "scripts" / "rounds"


def test_dry_round_runs_in_the_dry_tree():
    text = (ROOT / "d01-dry" / "spacev.sh").read_text()
    assert "RECAL_DRY=1" in text and "/data/runs/dry" in text


def test_dry_scripts_differ_only_by_dataset():
    base = (ROOT / "d01-dry" / "spacev.sh").read_text()
    for d in ("triviaqa", "laion", "medrag"):
        assert (ROOT / "d01-dry" / f"{d}.sh").read_text() == base.replace("spacev", d)
