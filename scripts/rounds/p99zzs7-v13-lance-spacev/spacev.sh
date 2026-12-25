#!/bin/bash
# p99zzs7-v13-lance-spacev: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p99zzs7-v13-lance-spacev spacev
