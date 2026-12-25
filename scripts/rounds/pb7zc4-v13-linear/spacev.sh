#!/bin/bash
# pb7zc4-v13-linear: spacev (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pb7zc4-v13-linear spacev
