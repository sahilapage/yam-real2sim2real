#!/bin/bash
# Teacher data -> student -> test, then rounds where the student drives, the teacher takes over, and the student is retrained on everything.
# usage: train_loop.sh [WORKERS] [ROUNDS] [START_CKPT]
source "$(dirname "$0")/env.sh"; cd "$ROOT" || exit 1; W=${1:-9}; ROUNDS=${2:-2}; START=$3; mkdir -p out data
collect() { P=(); for i in $(seq 0 $((W-1))); do python sim/collect.py "$1" $(($2+i)) "$3" "$W" $4 > "out/$(basename "$1")_$i.log" 2>&1 & P+=($!); done; wait "${P[@]}"; }
collect data/teach 430000 $((1500/W)); D=data/teach; mkdir -p out/v1
python learning/train.py $D out/v1 110 80 $START | tee out/v1/train.log; scripts/evaluate.sh out/v1/final.pt v1 810000 810047
for r in $(seq "$ROUNDS"); do
  SOCK=$(mktemp -u /tmp/yam_XXXXXX); python learning/serve.py out/v$r/final.pt "$SOCK" > out/serve.log 2>&1 & SERVER=$!; until [ -S "$SOCK" ]; do kill -0 $SERVER || exit 1; sleep 1; done
  collect data/fix$r $((430000+100000*r)) $((405/W)) "$SOCK"; kill $SERVER; D=$D,data/fix$r; n=$((r+1)); mkdir -p out/v$n
  python learning/train.py $D out/v$n 50 80 out/v$r/final.pt | tee out/v$n/train.log; scripts/evaluate.sh out/v$n/final.pt v$n 810000 810047
done
