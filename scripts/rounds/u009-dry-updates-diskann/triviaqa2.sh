#!/bin/bash
# u009-dry-updates-diskann: triviaqa2 (spacev)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=spacev-on-triviaqa2
export RECAL_UPD_MAXQ=45000 RECAL_UPD_SCHEDULES=burst RECAL_UPD_SEEDS=0 RECAL_UPD_VARIANTS=debt,frozen
T=simulations/approximate_hits/results/baselines/tuned
mkdir -p "$T"
F=aker_spacev-aker-0.6_b0.01_T0.9_k10.json
[ -e "$T/$F" ] || aws s3 cp "s3://${RECAL_BUCKET}/runs/final/t02-copy-baseline-runs/spacev/baseline_runs_copy/files/baselines/tuned/$F" "$T/$F" --only-show-errors
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u009-dry-updates-diskann spacev
