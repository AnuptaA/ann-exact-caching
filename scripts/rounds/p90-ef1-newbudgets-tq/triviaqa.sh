#!/bin/bash
# p90-ef1-newbudgets-tq: triviaqa (published for triviaqa2, untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
exec "$PY" scripts/rounds/run.py p90-ef1-newbudgets-tq triviaqa
