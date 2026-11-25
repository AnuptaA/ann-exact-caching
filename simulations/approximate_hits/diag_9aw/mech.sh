#!/bin/bash
# mechanism runs, LAION-Prompts 1%, final config, deterministic graph, seeds 0-1, every run dumps diagnostics
#   from the 50K-built cache, full stream:  P (Patch), PX (Patch, exact labels for every scoring-side request),
#                                           L (legacy), F (frozen)
#   from the 20K warm-up, to 60K:           P20, PX20
cd /local/home/jialind/ann-exact-caching
l=$(grep "/final/rc-diffusiondb/b0.01/headline " /tmp/mx/v2_headline.txt | head -1)
base=$(echo "$l" | sed 's/.*|| { //; s/ > .*//')
LEG="--og-repop exchange --no-og-marginal --no-og-score-all --no-og-cand-audits"
for seed in 0 1; do
  for v in P PX L F P20 PX20; do
    case $v in
      P) extra="--warmup 50000";;
      PX) extra="--warmup 50000 --og-score-src window-exact";;
      L) extra="--warmup 50000 $LEG";;
      F) extra="--warmup 50000 --og-freeze-after 50000";;
      P20) extra="--max-queries 60000";;
      PX20) extra="--max-queries 60000 --og-score-src window-exact";;
    esac
    d=/tmp/mx/mc_${v}_s$seed; mkdir -p $d; rm -rf $d/*
    echo "CORE_SEQ_BUILD=1 $(echo "$base" | sed "s#--out [^ ]*#$extra --og-dump $d/dump --out $d#; s#--seed [0-9]*#--seed $seed#")" > $d/cmd.sh
    setsid nohup bash $d/cmd.sh > $d/log.txt 2>&1 &
  done
done
