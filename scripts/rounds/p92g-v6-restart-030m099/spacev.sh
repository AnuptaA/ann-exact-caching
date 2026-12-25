#!/bin/bash
# p92g-v6-restart-030m099: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p92g-v6-restart-030m099 spacev
