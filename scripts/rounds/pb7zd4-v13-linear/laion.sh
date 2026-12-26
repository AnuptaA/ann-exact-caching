#!/bin/bash
# pb7zd4-v13-linear: laion (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pb7zd4-v13-linear laion
