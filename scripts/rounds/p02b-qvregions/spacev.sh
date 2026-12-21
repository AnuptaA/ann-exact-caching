#!/bin/bash
# p02b-qvregions: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p02b-qvregions spacev
