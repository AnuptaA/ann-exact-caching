#!/bin/bash
# p19-scale-qvcache: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p19-scale-qvcache spacev
