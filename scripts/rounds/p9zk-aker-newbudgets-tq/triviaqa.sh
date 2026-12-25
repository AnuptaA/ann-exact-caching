#!/bin/bash
# p9zk-aker-newbudgets-tq: p62-aker-newbudgets (tune, select, time Aker and Proximity+ at 0.3% and 3%), both Zipf (timed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
# Zipf 0.99 first
RECAL_CELLS=triviaqa-ip-0.99:0.03,triviaqa-ip-0.99:0.003 "$PY" scripts/rounds/run.py p62-aker-newbudgets triviaqa || exit 1
RECAL_CELLS=triviaqa-ip-0.6:0.03,triviaqa-ip-0.6:0.003 exec "$PY" scripts/rounds/run.py p62-aker-newbudgets triviaqa
