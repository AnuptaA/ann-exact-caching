#!/bin/bash
# p03c-aker-timed: medrag
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p03c-aker-timed medrag
