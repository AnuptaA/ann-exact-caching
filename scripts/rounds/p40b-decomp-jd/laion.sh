#!/bin/bash
# p40b-decomp-jd: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p40b-decomp-jd laion
