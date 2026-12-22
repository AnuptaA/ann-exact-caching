#!/bin/bash
# p16d-qvcache-rerun: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p16d-qvcache-rerun spacev
