#!/bin/bash
# u163-recal-state-timed-laion-split: laion (untimed state run first, then timed steps, serial)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u163-recal-state-timed-laion-split laion
