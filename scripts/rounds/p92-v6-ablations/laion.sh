#!/bin/bash
# p92-v6-ablations: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p92-v6-ablations laion
