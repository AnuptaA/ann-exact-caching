#!/bin/bash
# pb7zc3-v13-scanfrac: laion (timed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pb7zc3-v13-scanfrac laion
