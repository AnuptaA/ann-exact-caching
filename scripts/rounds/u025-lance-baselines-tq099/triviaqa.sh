#!/bin/bash
# u025-lance-baselines-tq099: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_LB_ZIPF=0.99
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u025-lance-baselines-tq099 triviaqa
