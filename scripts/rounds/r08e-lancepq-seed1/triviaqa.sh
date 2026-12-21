#!/bin/bash
# r08e-lancepq-seed1: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py r08e-lancepq-seed1 triviaqa
