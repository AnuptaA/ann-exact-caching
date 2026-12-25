#!/bin/bash
# pc1-v13-allshells: spacev (timed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pc1-v13-allshells spacev
