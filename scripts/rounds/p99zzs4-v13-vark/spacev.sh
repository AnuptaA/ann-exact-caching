#!/bin/bash
# p99zzs4-v13-vark: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p99zzs4-v13-vark spacev
