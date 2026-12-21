#!/bin/bash
# r15-lancebg: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py r15-lancebg triviaqa
