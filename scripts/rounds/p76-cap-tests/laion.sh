#!/bin/bash
# p76-cap-tests: laion (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p76-cap-tests laion
