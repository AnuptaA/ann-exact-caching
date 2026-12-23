#!/bin/bash
# p35-tq-p07-spacev: TriviaQA p07-tsweep (T = 0.8, 0.85, 0.95, untimed) hosted on the SPACEV instance;
# results in S3 under triviaqa-spacev. Needs only the TriviaQA inputs.
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
free_gb=$(df -P --block-size=1G . | awk 'NR==2 {print $4}')
if [ "$free_gb" -lt 170 ]; then
  echo "BLOCKED: ${free_gb} GB free, TriviaQA inputs need about 142 GB"
  exit 1
fi
export RECAL_S3_LABEL=triviaqa-spacev RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
"$PY" scripts/rounds/run.py p07-tsweep "$DS"
