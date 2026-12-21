#!/bin/bash
# r08f-qvcache-det: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py r08f-qvcache-det spacev
