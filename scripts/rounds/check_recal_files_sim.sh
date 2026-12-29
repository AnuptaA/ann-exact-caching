#!/bin/bash
# Exit 1 unless ReCal's own files equal recal-final-v13 and online_sim.py is the file of the original update, scaling and K=100 runs.
SIM_HASH=e360732fff9dcec85d48fb88285d6052791d3836
git fetch -q origin "refs/tags/recal-final-v13:refs/tags/recal-final-v13" 2>/dev/null
git rev-parse -q --verify refs/tags/recal-final-v13 > /dev/null || { echo "tag recal-final-v13 missing"; exit 1; }
A=simulations/approximate_hits
if ! git diff --quiet recal-final-v13 HEAD -- recal $A/core_cache.py $A/greedy_population.py $A/shell_index.py \
    $A/accounting.py $A/eval_core.py $A/tune_core.py $A/cachecore; then
    echo "ReCal files differ from recal-final-v13:"
    git diff --stat recal-final-v13 HEAD -- recal $A/core_cache.py $A/greedy_population.py $A/shell_index.py \
        $A/accounting.py $A/eval_core.py $A/tune_core.py $A/cachecore
    exit 1
fi
if ! git diff --quiet HEAD -- recal $A; then
    echo "uncommitted changes to tracked files under recal or $A"
    exit 1
fi
if [ "$(git hash-object $A/online_sim.py)" != "$SIM_HASH" ]; then
    echo "online_sim.py is not the pinned file $SIM_HASH"
    exit 1
fi
echo "ReCal files identical to recal-final-v13; online_sim.py is $SIM_HASH; at $(git rev-parse HEAD)"
