#!/bin/bash
# Mild against strong augmentation, W1A8 RetNet, 2,000 steps, one seed. Same thermal pause as full/run.sh.
cd "$(dirname "$0")/.."
P=~/anaconda3/envs/starkml/bin/python
t() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader; }
for A in "mild train" "strong train" "strong train2"; do
  set -- $A
  $P -W ignore -u train.py --name ab_$1_$2 --seed 0 --steps 2000 --aug $1 --data $2 --out aug_ab/results.tsv \
    --set mixer=retnet opt=adam abits=8 D=112 lr=2e-3 lrL=1e-1 > aug_ab/$1_$2.log 2>&1 &
  J=$!; hot=0
  while kill -0 $J 2>/dev/null; do
    sleep 5
    [ "$(t)" -gt 94 ] && hot=$((hot+1)) || hot=0
    if [ $hot -ge 6 ]; then kill -STOP $J; while [ "$(t)" -gt 80 ]; do sleep 10; done; kill -CONT $J; hot=0; fi
  done
  wait $J || echo "FAILED $A"
done
cat aug_ab/results.tsv; tail -n 3 aug_ab/*.log
