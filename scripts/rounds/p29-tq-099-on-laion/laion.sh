#!/bin/bash
# p29-tq-099-on-laion: the TriviaQA p04-qvcache 0.99 cell at 1% on the idle LAION instance (untimed steps only).
# Results go to S3 under triviaqa-laion; p06e takes the first finished setting from any peer label.
DS=triviaqa
cd "${RECAL_REPO:-/data/thesis}" || exit 1
PY="${RECAL_PY:-.venv-core/bin/python}"
free_gb=$(df -P --block-size=1G . | awk 'NR==2 {print $4}')
if [ "$free_gb" -lt 200 ]; then
  echo "BLOCKED: ${free_gb} GB free, TriviaQA inputs need about 150 GB"
  exit 1
fi
export RECAL_S3_LABEL=triviaqa-laion RECAL_OWN_LATENCY=1 RECAL_STEPS=untimed
"$PY" scripts/rounds/peer.py fetch-inputs || exit 1
RECAL_CELLS=triviaqa-ip-0.99:0.01 "$PY" scripts/rounds/run.py p04-qvcache "$DS"
