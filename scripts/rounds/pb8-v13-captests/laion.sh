#!/bin/bash
# pb8-v13-captests: laion (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pb8-v13-captests laion
