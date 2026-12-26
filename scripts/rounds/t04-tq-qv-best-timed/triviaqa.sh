#!/bin/bash
# t04-tq-qv-best-timed: triviaqa (single-client QVCache latency of the best TQ0.99 1% full run)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py t04-tq-qv-best-timed triviaqa
