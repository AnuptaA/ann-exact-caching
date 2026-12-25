#!/bin/bash
# p9zzm8-updates-tq-v13: TriviaQA data updates (ReCal arms) on the exact backend, final-v6 on the v13 core, hosted on the MedRAG instance, untimed
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
exec "$PY" scripts/rounds/run.py p9zzm8-updates-tq-v13 "$DS"
