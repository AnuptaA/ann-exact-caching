"""Round names sort (C locale, as the waiter runs them) in dependency order."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "scripts" / "rounds"
FINAL = sorted(d.name for d in ROOT.glob("p[0-9][0-9]-*") if d.is_dir())

# round: rounds whose outputs or images it needs
NEEDS = {
    "p05-qvregions": ["p04-qvcache"],
    "p06-replay": ["p01-latency", "p03-aker", "p04-qvcache"],
    "p07-tsweep": ["p02-headline", "p03-aker", "p04-qvcache"],
    "p09-vark": ["p02-headline", "p08-k100prep"],
    "p10-ablations": ["p02-headline"],
    "p12-drift": ["p03-aker", "p04-qvcache"],
    "p17-scale-ours": ["p16-scale-prep"],
    "p18-scale-aker": ["p03-aker", "p16-scale-prep"],
    "p19-scale-qvcache": ["p04-qvcache", "p16-scale-prep"],
}


def test_final_rounds_exist():
    assert len(FINAL) == 17


def test_dependencies_sort_first():
    for name, needs in NEEDS.items():
        assert name in FINAL
        for other in needs:
            assert other in FINAL and other < name, f"{name} needs {other}"
