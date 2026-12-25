#!/bin/bash
# pa8-v6-latency: laion (timed steps, serial; baseline recordings from the existing p06b-replay manifest)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BASELINE_ARMS="${RECAL_BASELINE_ARMS:-${RECAL_RUNS:-/data/runs/final}/p06b-replay/laion/timed_arms.json}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py pa8-v6-latency laion
