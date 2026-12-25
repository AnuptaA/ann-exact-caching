#!/bin/bash
# p9zm-tq-qv-timed: triviaqa (QVCache timed step, both Zipf, 0.3% and 3%, with the settings tuned by p64-qvcache-newbudgets on the peers)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
# Zipf 0.99 first
RECAL_CELLS=triviaqa-ip-0.99:0.03,triviaqa-ip-0.99:0.003 "$PY" scripts/rounds/run.py p9zm-tq-qv-timed triviaqa || exit 1
RECAL_CELLS=triviaqa-ip-0.6:0.03,triviaqa-ip-0.6:0.003 exec "$PY" scripts/rounds/run.py p9zm-tq-qv-timed triviaqa
