#!/bin/bash
# p99zzse-v13-oracle099: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p99zzse-v13-oracle099 spacev
