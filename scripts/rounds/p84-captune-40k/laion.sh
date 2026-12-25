#!/bin/bash
# p84-captune-40k: laion (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p84-captune-40k laion
