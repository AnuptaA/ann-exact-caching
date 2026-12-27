#!/bin/bash
# u010c-lance-baselines-tq06: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_LB_ZIPF=0.6
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py u010c-lance-baselines-tq06 triviaqa
