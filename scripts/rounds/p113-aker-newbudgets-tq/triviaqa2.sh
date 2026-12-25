#!/bin/bash
# p113-aker-newbudgets-tq: p62-aker-newbudgets (tune, select, time Aker and Proximity+ at 0.3% and 3%), Zipf 0.99 here (timed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa2 RECAL_OWN_LATENCY=1
RECAL_CELLS=triviaqa-ip-0.99:0.03,triviaqa-ip-0.99:0.003 exec "$PY" scripts/rounds/run.py p62-aker-newbudgets triviaqa
