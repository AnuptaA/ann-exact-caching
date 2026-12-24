#!/bin/bash
# p60-ef1-newbudgets: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p60-ef1-newbudgets spacev
