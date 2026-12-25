#!/bin/bash
# p96b-v6-drift-extra: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p96b-v6-drift-extra spacev
