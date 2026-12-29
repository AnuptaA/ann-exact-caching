#!/bin/bash
# u099-recal-state-full2: triviaqa (published for triviaqa2, untimed)
cd "${RECAL_REPO:-/data/thesis}" || exit 1
bash scripts/rounds/u098-recal-state-full/check_recal_files.sh || exit 1
export RECAL_BUCKET="${RECAL_BUCKET:?set RECAL_BUCKET}"
export RECAL_S3_LABEL=triviaqa2 RECAL_OWN_LATENCY=1
export RECAL_STEPS=untimed
PY="${RECAL_PY:-.venv-core/bin/python}"
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
exec "$PY" scripts/rounds/run.py u099-recal-state-full2 triviaqa
