#!/bin/bash
# p99a-latency-v6: medrag (timed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p99a-latency-v6 medrag
