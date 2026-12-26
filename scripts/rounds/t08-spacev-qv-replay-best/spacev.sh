#!/bin/bash
# t08-spacev-qv-replay-best: spacev (anchored throughput replay of the changed QVCache picks)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:-recal-eval-aa}"
exec "${RECAL_PY:-.venv-core/bin/python}" scripts/rounds/run.py t08-spacev-qv-replay-best spacev
