#!/bin/bash
# p97-drift-extra-v6: triviaqa (published for triviaqa2, untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
exec "$PY" scripts/rounds/run.py p97-drift-extra-v6 triviaqa
