#!/bin/bash
# p30-tq-drift-spacev: TriviaQA drift rounds (p12-drift, p21-drift-extra) hosted on the SPACEV instance, untimed steps only
# (moved here from MedRAG, which is busy); results in S3 under triviaqa-spacev
# Needs: the TriviaQA inputs, the QVCache setting of the 0.6 cell at 1% (p04 on triviaqa2) and the untimed Aker and
# Proximity+ drift runs of p03-aker (triviaqa2), all fetched from S3.
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
export RECAL_S3_LABEL=triviaqa-spacev RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
free_gb=$(df -P --block-size=1G . | awk 'NR==2 {print $4}')
if [ "$free_gb" -lt 180 ]; then
  echo "BLOCKED: ${free_gb} GB free, TriviaQA inputs need about 142 GB"
  exit 1
fi
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
"$PY" scripts/rounds/baseline_settings.py qv-cell triviaqa-ip-0.6 0.01 10 || exit 1
"$PY" scripts/rounds/peer.py fetch-qv triviaqa-ip-0.6 0.01 --wait-minutes 0 || exit 1
"$PY" scripts/rounds/peer.py fetch-aker-drift triviaqa-ip-0.6 0.01 shift || exit 1
bad=0
for r in p12-drift p21-drift-extra; do
  "$PY" scripts/rounds/run.py "$r" "$DS" || bad=1
done
exit $bad
