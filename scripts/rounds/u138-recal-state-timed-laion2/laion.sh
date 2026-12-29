#!/bin/bash
# u138-recal-state-timed-laion2: laion (timed, serial)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_BASELINE_ARMS="${RECAL_BASELINE_ARMS:-${RECAL_RUNS:-/data/runs/final}/p06b-replay/laion/timed_arms.json}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u138-recal-state-timed-laion2 laion
