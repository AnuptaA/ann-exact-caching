#!/bin/bash
# p77f-collect-baselines: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p77f-collect-baselines spacev
