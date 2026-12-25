#!/bin/bash
# p95d2-v6-seeds12-030m099: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p95d2-v6-seeds12-030m099 spacev
