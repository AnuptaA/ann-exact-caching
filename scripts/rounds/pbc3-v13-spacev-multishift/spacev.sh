#!/bin/bash
# pbc3-v13-spacev-multishift: spacev (untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pbc3-v13-spacev-multishift spacev
