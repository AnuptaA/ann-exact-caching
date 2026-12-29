#!/bin/bash
# t13b-probe-spare: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py t13b-probe-spare triviaqa
