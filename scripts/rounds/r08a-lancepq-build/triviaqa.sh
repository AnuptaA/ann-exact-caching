#!/bin/bash
# r08a-lancepq-build: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py r08a-lancepq-build triviaqa
