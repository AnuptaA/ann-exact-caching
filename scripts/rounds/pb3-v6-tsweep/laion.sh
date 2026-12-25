#!/bin/bash
# pb3-v6-tsweep: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pb3-v6-tsweep laion
