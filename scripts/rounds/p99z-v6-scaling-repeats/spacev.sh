#!/bin/bash
# p99z-v6-scaling-repeats: spacev
cd "${RECAL_REPO:-/data/thesis}" || exit 1
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py p99z-v6-scaling-repeats spacev
