#!/bin/bash
# p94a-v6-clearing-030m099: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p94a-v6-clearing-030m099 spacev
