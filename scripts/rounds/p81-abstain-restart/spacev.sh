#!/bin/bash
# p81-abstain-restart: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p81-abstain-restart spacev
