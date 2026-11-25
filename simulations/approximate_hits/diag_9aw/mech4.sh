#!/bin/bash
# exact kNN over the cached vectors (no graph: --core-ef1 0 --core-ef2 0), from the 20K warm-up to 60K, with dumps:
#   P20E = Patch, L20E = legacy. LAION 1%, final config otherwise, seeds 0-1
cd /local/home/jialind/ann-exact-caching
l=$(grep "/final/rc-diffusiondb/b0.01/headline " /tmp/mx/v2_headline.txt | head -1)
base=$(echo "$l" | sed 's/.*|| { //; s/ > .*//')
LEG="--og-repop exchange --no-og-marginal --no-og-score-all --no-og-cand-audits"
for seed in 0 1; do
  for v in P20E L20E; do
    extra="--max-queries 60000"; [ $v = L20E ] && extra="$extra $LEG"
    d=/tmp/mx/mc_${v}_s$seed; mkdir -p $d; rm -rf $d/*
    echo "CORE_SEQ_BUILD=1 $(echo "$base" | sed "s#--core-ef1 [0-9]*#--core-ef1 0#; s#--core-ef2 [0-9]*#--core-ef2 0#; s#--out [^ ]*#$extra --og-dump $d/dump --out $d#; s#--seed [0-9]*#--seed $seed#")" > $d/cmd.sh
    setsid nohup bash $d/cmd.sh > $d/log.txt 2>&1 &
  done
done
