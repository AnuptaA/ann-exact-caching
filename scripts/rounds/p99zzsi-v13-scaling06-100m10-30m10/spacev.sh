#!/bin/bash
# p99zzsi-v13-scaling06-100m10-30m10: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p99zzsi-v13-scaling06-100m10-30m10 spacev
