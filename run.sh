#!/bin/bash
# Runs the method on one instance from the repository root, from the screening of the grammar to the thirty final rules.
# Needs the programs in bin/, and the solver routes and the thirty baseline rules of the instance in results/.
set -eu
i=$1
python3 terminals/screen.py $i
python3 reference/refset.py $i
python3 terminals/rank.py $i
mkdir -p results/ga results/traces
for l in route_L route_Lbar set_L set_Lbar; do
  u=$(paste -sd, results/lists/${i}_$l.txt)
  bin/ga $i --universe $u --gate
  bin/ga $i --universe $u --cache results/ga/${i}_$l.evcache --xcache results/ga/$i.xcache > results/ga/${i}_$l.log
done
t=$(python3 select/choose.py $i)
bin/gen_trace $i --terms none --out results/traces/${i}_nsgp.json
if [ "$t" = none ]; then
  cp results/traces/${i}_nsgp.json results/traces/${i}_sigp.json
else
  bin/gen_trace $i --terms $t --out results/traces/${i}_sigp.json
fi
