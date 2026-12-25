#!/bin/bash
# p80b-collect-baselines: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p80b-collect-baselines spacev
