#!/bin/bash
# p16f-drift-rerun: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p16f-drift-rerun spacev
