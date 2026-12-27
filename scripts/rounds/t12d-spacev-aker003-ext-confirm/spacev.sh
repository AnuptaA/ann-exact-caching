#!/bin/bash
# t12d-spacev-aker003-ext-confirm: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_AKER_TAG=${RECAL_AKER_TAG:-_t12}
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py t12d-spacev-aker003-ext-confirm spacev
