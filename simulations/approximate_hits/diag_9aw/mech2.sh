#!/bin/bash
# scoring-set size dose-response from the 50K-built cache (LAION 1%, final config, deterministic graph, seeds 0-1, full stream):
#   PX40 = Patch, exact labels for every scoring-side request, 40K window (~20K exact scoring requests, like the warm-up's)
#   P40  = Patch, normal labels (misses + audited hits x 1/rate), 40K window
cd /local/home/jialind/ann-exact-caching
l=$(grep "/final/rc-diffusiondb/b0.01/headline " /tmp/mx/v2_headline.txt | head -1)
base=$(echo "$l" | sed 's/.*|| { //; s/ > .*//')
for seed in 0 1; do
  for v in PX40 P40; do
    case $v in
      PX40) extra="--warmup 50000 --og-score-src window-exact --og-window 40000";;
      P40) extra="--warmup 50000 --og-window 40000";;
    esac
    d=/tmp/mx/mc_${v}_s$seed; mkdir -p $d; rm -rf $d/*
    echo "CORE_SEQ_BUILD=1 $(echo "$base" | sed "s#--out [^ ]*#$extra --og-dump $d/dump --out $d#; s#--seed [0-9]*#--seed $seed#")" > $d/cmd.sh
    setsid nohup bash $d/cmd.sh > $d/log.txt 2>&1 &
  done
done
