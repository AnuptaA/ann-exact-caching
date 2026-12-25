#!/bin/bash
# p77d-collect-baselines: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p77d-collect-baselines spacev
