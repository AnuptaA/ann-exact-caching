#!/bin/bash
# pc4-v13-linear: triviaqa (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pc4-v13-linear triviaqa
