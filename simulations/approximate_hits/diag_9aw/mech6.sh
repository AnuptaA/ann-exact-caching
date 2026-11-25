#!/bin/bash
# from the 20K warm-up to 60K, 40K window: PXW = exact labels for every scoring-side request; PW = normal labels. seeds 0-1
cd /local/home/jialind/ann-exact-caching
l=$(grep "/final/rc-diffusiondb/b0.01/headline " /tmp/mx/v2_headline.txt | head -1)
base=$(echo "$l" | sed 's/.*|| { //; s/ > .*//')
for seed in 0 1; do
  for v in PXW20 PW20; do
    extra="--max-queries 60000 --og-window 40000"; [ $v = PXW20 ] && extra="$extra --og-score-src window-exact"
    d=/tmp/mx/mc_${v}_s$seed; mkdir -p $d; rm -rf $d/*
    echo "CORE_SEQ_BUILD=1 $(echo "$base" | sed "s#--out [^ ]*#$extra --og-dump $d/dump --out $d#; s#--seed [0-9]*#--seed $seed#")" > $d/cmd.sh
    setsid nohup bash $d/cmd.sh > $d/log.txt 2>&1 &
  done
done
