#!/bin/bash
# p9zyd-tq-v6-drift-medrag: TriviaQA drift, extra drift and unservable shift on final-v6, hosted on the MedRAG instance, untimed
# Needs the QVCache setting of the 0.6 cell at 1% and the untimed Aker and Proximity+ drift runs of p03-aker (triviaqa2), fetched from S3.
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
"$PY" scripts/rounds/baseline_settings.py qv-cell triviaqa-ip-0.6 0.01 10 || exit 1
"$PY" scripts/rounds/peer.py fetch-qv triviaqa-ip-0.6 0.01 --wait-minutes 0 || exit 1
"$PY" scripts/rounds/peer.py fetch-aker-drift triviaqa-ip-0.6 0.01 shift || exit 1
bad=0
for r in p96-drift-v6 p97-drift-extra-v6; do
  "$PY" scripts/rounds/run.py "$r" "$DS" || bad=1
done
exit $bad
