#!/bin/bash
# p99zzs2-v6-spacev-drift-replay: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p99zzs2-v6-spacev-drift-replay spacev
