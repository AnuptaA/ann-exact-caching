#!/bin/bash
# t13a-probe-disk: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py t13a-probe-disk triviaqa
