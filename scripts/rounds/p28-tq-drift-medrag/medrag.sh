#!/bin/bash
# p28-tq-drift-medrag: TriviaQA drift rounds (p12-drift, p21-drift-extra) hosted on the MedRAG instance, untimed steps only
# (moved from triviaqa2, which is busy with p04-qvcache); results in S3 under triviaqa-medrag
# Needs: the TriviaQA inputs, the QVCache setting of the 0.6 cell at 1% (p04 on triviaqa2) and the untimed Aker and
# Proximity+ drift runs of p03-aker (triviaqa2), all fetched from S3.
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa-medrag RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
"$PY" scripts/rounds/baseline_settings.py qv-cell triviaqa-ip-0.6 0.01 10 || exit 1
"$PY" scripts/rounds/peer.py fetch-qv triviaqa-ip-0.6 0.01 --wait-minutes 0 || exit 1
"$PY" scripts/rounds/peer.py fetch-aker-drift triviaqa-ip-0.6 0.01 shift || exit 1
bad=0
for r in p12-drift p21-drift-extra; do
  "$PY" scripts/rounds/run.py "$r" "$DS" || bad=1
done
exit $bad
