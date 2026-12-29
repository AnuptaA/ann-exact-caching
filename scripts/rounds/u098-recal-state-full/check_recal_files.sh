#!/bin/bash
# Exit 1 unless ReCal's own files equal the recal-final-v13 tag.
git fetch -q origin "refs/tags/recal-final-v13:refs/tags/recal-final-v13" 2>/dev/null
git rev-parse -q --verify refs/tags/recal-final-v13 > /dev/null || { echo "tag recal-final-v13 missing"; exit 1; }
A=simulations/approximate_hits
if ! git diff --quiet recal-final-v13 HEAD -- recal $A/core_cache.py $A/greedy_population.py $A/shell_index.py \
    $A/accounting.py $A/eval_core.py $A/tune_core.py $A/online_sim.py $A/cachecore; then
    echo "ReCal files differ from recal-final-v13:"
    git diff --stat recal-final-v13 HEAD -- recal $A
    exit 1
fi
echo "ReCal files identical to recal-final-v13 at $(git rev-parse HEAD)"
