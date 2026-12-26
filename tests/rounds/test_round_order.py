"""Round names sort (C locale, as the waiter runs them) in dependency order."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "scripts" / "rounds"
FINAL = sorted(d.name for pat in ("p[0-9][0-9a-z]*-*", "pa[0-9]-*", "pb[0-9]-*", "pba[0-9]-*", "pbc[0-9]-*") for d in ROOT.glob(pat) if d.is_dir() and "dry" not in d.name)

# round: rounds whose outputs or images it needs
NEEDS = {
    "p06b-replay": ["p01e-latency", "p03c-aker-timed", "p04-qvcache"],
    "p06e-tq-replay": ["p01e-latency", "p03c-aker-timed"],
    "p07-tsweep": ["p02-headline", "p03-aker", "p04-qvcache"],
    "p09-vark": ["p02-headline", "p08-k100prep"],
    "p10-ablations": ["p02-headline"],
    "p10b-ablations": ["p02-headline"],
    "p10c-oracle": ["p02-headline"],
    "p10d-oracle": ["p02-headline"],
    "p12-drift": ["p03c-aker-timed", "p04-qvcache"],
    "p16f-drift-rerun": ["p16c-aker-timed", "p16d-qvcache-rerun"],
    "p16e-drift-rerun": ["p12-drift", "p16c-aker-timed", "p16d-qvcache-rerun"],
    "p16b-qvcache-rerun": ["p04-qvcache"],
    "p16d-qvcache-rerun": ["p04-qvcache"],
    "p17a-scale-ours": ["p16-scale-prep", "p17-scale-prep10m"],
    "p17b-scale-ours-rerun": ["p16-scale-prep", "p17-scale-prep10m", "p17a-scale-ours"],
    "p18b-scale-aker": ["p03-aker", "p16-scale-prep", "p17-scale-prep10m"],
    "p20-sensitivity": ["p02-headline"],
    "p21-drift-extra": ["p12-drift", "p03-aker", "p04-qvcache"],
    "p40b-decomp-jd": ["p02-headline"],
    "p51-scale-tuned": ["p16-scale-prep", "p17-scale-prep10m", "p50-scale-tune"],
    "p67-cutoff-diag": ["p16-scale-prep", "p50-scale-tune"],
    "p77e-label-check": ["p16-scale-prep", "p17-scale-prep10m"],
    "p80b-collect-baselines": ["p18b-scale-aker"],
    "p81-abstain-restart": ["p16-scale-prep", "p50-scale-tune"],
    "p88-noise-test": ["p16-scale-prep", "p50-scale-tune"],
    "p55-cachew": ["p01e-latency", "p06b-replay"],
    "p61-headline-newbudgets": ["p02-headline", "p60-ef1-newbudgets"],
    "p62-aker-newbudgets": ["p03-aker"],
    "p63-latency-newbudgets": ["p01e-latency", "p60-ef1-newbudgets"],
    "p64-qvcache-newbudgets": ["p04-qvcache"],
    "p65-tq-qv-timed": ["p04-qvcache", "p64-qvcache-newbudgets"],
    "p66-qvtimed-upload": ["p64-qvcache-newbudgets"],
    "p70-rcost": ["p01e-latency"],
    "p72-r-sweep": ["p02-headline", "p40b-decomp-jd"],
    "p74-r250-runs": ["p02-headline", "p72-r-sweep", "p73-r250-labels"],
    "p76-cap-tests": ["p02-headline", "p73-r250-labels", "p74-r250-runs"],
    "p78-captune": ["p02-headline", "p73-r250-labels"],
    "p83-captune-deep": ["p82-r1000-labels", "p78-captune"],
    "p84-captune-40k": ["p02-headline", "p73-r250-labels"],
    "p85-r1000-ext-40k": ["p82-r1000-labels"],
    "p86-captune-deep-40k": ["p84-captune-40k", "p85-r1000-ext-40k"],
    "p91-headline-v6": ["p02-headline", "p90-ef1-newbudgets-tq"],
    "p98za-headline-v6": ["p02-headline"],
    "p98zb-tsweep-v6": ["p98za-headline-v6"],
    "p98zc-vark-v6": ["p98za-headline-v6"],
    "p98zd-ablations-v6": ["p98za-headline-v6"],
    "p98ze-sensitivity-v6": ["p98za-headline-v6"],
    "p98zf-drift-v6": ["p98za-headline-v6"],
    "p98zg-drift-extra-v6": ["p98zf-drift-v6"],
    "p9zx1-headline-seeds-v6": ["p98za-headline-v6"],
    "p9zx2-vark-k15-v6": ["p98za-headline-v6"],
    "p9zx3-restart-factors-v6": ["p98za-headline-v6", "p98zb-tsweep-v6"],
    "pa1-v6-headline": ["p02-headline", "p73-r250-labels"],
    "pa2-v6-ablations": ["pa1-v6-headline"],
    "pa3-v6-tsweep": ["pa1-v6-headline"],
    "pa4-v6-sensitivity": ["pa1-v6-headline"],
    "pa5-v6-drift": ["pa1-v6-headline"],
    "pa6-v6-drift-extra": ["pa5-v6-drift"],
    "pb1-v6-headline": ["p02-headline", "p73-r250-labels"],
    "pb2-v6-ablations": ["pb1-v6-headline"],
    "pb3-v6-tsweep": ["pb1-v6-headline"],
    "pb4-v6-sensitivity": ["pb1-v6-headline"],
    "pb5-v6-drift": ["pb1-v6-headline"],
    "pb6-v6-drift-extra": ["pb5-v6-drift"],
    "pb7-v13-lance": ["p13-lance"],
    "pb8-v13-captests": ["p73-r250-labels"],
    "pb9-v13-captune-40k": ["p73-r250-labels"],
    "pba1-v13-captests": ["p73-r250-labels"],
    "pba2-v13-captune-40k": ["p73-r250-labels"],
    "pbc2-v13-noshell-true": ["pb1-v6-headline", "p9zle-headline-v13-tq", "p9zzm1-headline-v13", "p94c-v6-headline-v13", "p99zzsa-v13-headline099"],
    "pbc3-v13-spacev-multishift": ["p94c-v6-headline-v13"],
    "pbc4-aker-bytecheck": ["p03-aker", "p03b-aker-k100"],
    "pbc5-v13-laion3pct-r100c50": ["pb1-v6-headline"],
    "pbc1-v13-exact-backend": ["pb1-v6-headline", "p9zle-headline-v13-tq", "p9zzm1-headline-v13"],
    "pa8-v6-latency": ["p01e-latency", "p06b-replay", "pa1-v6-headline"],
    "p9zza-latency-v6": ["p01e-latency", "p98za-headline-v6"],
    "p9zzb-replay-v6": ["p06b-replay", "p9zza-latency-v6"],
    "p9zzm1-headline-v13": ["p02-headline"],
    "p9zzm2-tsweep-v13": ["p9zzm1-headline-v13"],
    "p9zzm3-vark-v13": ["p9zzm1-headline-v13"],
    "p9zzm4-ablations-v13": ["p9zzm1-headline-v13"],
    "p9zzm5-sensitivity-v13": ["p9zzm1-headline-v13"],
    "p9zzm6-drift-v13": ["p9zzm1-headline-v13"],
    "p9zzm7-drift-extra-v13": ["p9zzm6-drift-v13"],
    "p9zzm8-updates-tq-v13": ["p11-updates"],
    "p9zzm9-lance-v13": ["p13b-lance"],
    "p9zzm7a-captune-medrag-v13": ["p9zzm1-headline-v13"],
    "p96-drift-v6": ["p03-aker"],
}


def test_final_rounds_exist():
    assert len(FINAL) == 171


def test_dependencies_sort_first():
    for name, needs in NEEDS.items():
        assert name in FINAL
        for other in needs:
            assert other in FINAL and other < name, f"{name} needs {other}"


def test_dry_rounds_sort_after_each_instances_latest_round():
    assert "p16a-dry-fixes" > "p16-scale-prep" and "p16a-dry-fixes" < "p16b-qvcache-rerun"
    assert "p22-dry-fixes" > "p21-drift-extra"
