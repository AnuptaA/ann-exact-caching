#!/bin/bash
# u105-recal-state-upd-gradual: triviaqa2 (spacev on the triviaqa2 instance)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/check_recal_files_sim.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=spacev-on-triviaqa2
export RECAL_UPD_SCHEDULES=gradual
T=simulations/approximate_hits/results/baselines/tuned
mkdir -p "$T"
F=aker_spacev-aker-0.6_b0.01_T0.9_k10.json
[ -e "$T/$F" ] || aws s3 cp "s3://${RECAL_BUCKET}/runs/final/t02-copy-baseline-runs/spacev/baseline_runs_copy/files/baselines/tuned/$F" "$T/$F" --only-show-errors
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u105-recal-state-upd-gradual spacev
