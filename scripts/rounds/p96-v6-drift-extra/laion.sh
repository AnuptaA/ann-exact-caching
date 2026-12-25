#!/bin/bash
# p96-v6-drift-extra: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p96-v6-drift-extra laion
