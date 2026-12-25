#!/bin/bash
# p99zzs3-v13-updates: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p99zzs3-v13-updates spacev
