#!/bin/bash
# p21-drift-extra: triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p21-drift-extra triviaqa
