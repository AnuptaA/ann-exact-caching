#!/bin/bash
# pb1-v6-headline: laion
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pb1-v6-headline laion
