#!/bin/bash
# legacy from the 20K warm-up to 60K with per-batch cache dumps (LAION 1%, final config, deterministic graph, seeds 0-1)
cd /local/home/jialind/ann-exact-caching
l=$(grep "/final/rc-diffusiondb/b0.01/headline " /tmp/mx/v2_headline.txt | head -1)
base=$(echo "$l" | sed 's/.*|| { //; s/ > .*//')
LEG="--og-repop exchange --no-og-marginal --no-og-score-all --no-og-cand-audits"
for seed in 0 1; do
  d=/tmp/mx/mc_L20_s$seed; mkdir -p $d; rm -rf $d/*
  echo "CORE_SEQ_BUILD=1 $(echo "$base" | sed "s#--out [^ ]*#--max-queries 60000 $LEG --og-dump $d/dump --out $d#; s#--seed [0-9]*#--seed $seed#")" > $d/cmd.sh
  setsid nohup bash $d/cmd.sh > $d/log.txt 2>&1 &
done
