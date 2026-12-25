#!/bin/bash
# p99zzsg-v13-latency099-newbudgets: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p99zzsg-v13-latency099-newbudgets spacev
