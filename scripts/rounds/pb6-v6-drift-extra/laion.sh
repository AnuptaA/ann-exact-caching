#!/bin/bash
# pb6-v6-drift-extra: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pb6-v6-drift-extra laion
