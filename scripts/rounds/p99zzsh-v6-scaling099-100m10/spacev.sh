#!/bin/bash
# p99zzsh-v6-scaling099-100m10: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p99zzsh-v6-scaling099-100m10 spacev
