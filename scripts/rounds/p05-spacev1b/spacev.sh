#!/bin/bash
# p05-spacev1b: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p05-spacev1b spacev
