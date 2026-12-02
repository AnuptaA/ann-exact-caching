#!/bin/bash
# 12-02 19:55: LanceDB live replays (lance/lance_jobs.py replay: 20 cells, arms none / ours / aker / proximity / qvcache_official,
# 16 clients, 8 backend processes, 8 cache workers, the last 10,000 queries), one cell at a time, after
#   - the LanceDB timed runs and their QVCache cells (LANCE_PIPELINE.DONE: the replays need every arm's recording), and
#   - the DiskANN k = 100 replays (DISK_P5.DONE: nothing else may run while a DiskANN replay measures).
# Every backend process first loads all IVF partitions into its index cache (one full-probe query; throughput_replay.lance_worker).
# AWS credentials (profile lance) were vended 19:42 UTC and expire 07:22 UTC (epoch 1796282575): no cell starts with less than
# 75 minutes left (a cell takes well under that). If it stops for that reason: re-vend (12 h) and run this script again (finished
# cells are skipped: each line checks for its output).
cd /local/home/jialind/ann-exact-caching
export AWS_PROFILE=lance TMPDIR=/dev/shm/lance-tmp LANCE_INDEX_CACHE_GB=12 RUST_LOG=error
mkdir -p /dev/shm/lance-tmp
LOG=/tmp/mx/lance_replays.log
P=simulations/approximate_hits
EXP=1796282575
while [ ! -f /tmp/mx/LANCE_PIPELINE.DONE ] || [ ! -f /tmp/mx/DISK_P5.DONE ]; do sleep 60; done
echo "$(date) start" >> $LOG
python3 $P/lance/lance_jobs.py replay >> $LOG 2>&1
while IFS= read -r line; do
  [ -z "$line" ] && continue
  out=$(echo "$line" | grep -o 'replay_lance_[^ ]*\.json' | head -n 1)
  [ -f "$P/results/throughput/$out" ] && continue
  left=$(( EXP - $(date +%s) ))
  if [ $left -lt 4500 ]; then
    echo "$(date) AWS credentials expire in $left s: stopped before $out (re-vend, then rerun this script)" >> $LOG
    exit 1
  fi
  echo "$(date) $out" >> $LOG
  timeout 2h bash -c "$line" < /dev/null
  echo "$(date) $out rc $?" >> $LOG
done < /tmp/mx/replay_lance.txt
echo "$(date) done" >> $LOG
touch /tmp/mx/LANCE_REPLAYS.DONE
