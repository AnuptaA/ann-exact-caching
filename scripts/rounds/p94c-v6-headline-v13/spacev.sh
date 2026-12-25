#!/bin/bash
# p94c-v6-headline-v13: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p94c-v6-headline-v13 spacev
