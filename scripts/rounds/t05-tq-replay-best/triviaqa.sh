#!/bin/bash
# t05-tq-replay-best: triviaqa (anchored throughput replay of TQ0.99 1%: ReCal and the best QVCache full run)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py t05-tq-replay-best triviaqa
