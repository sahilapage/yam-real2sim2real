#!/bin/bash
# Closed-loop test in simulation. usage: evaluate.sh CKPT NAME FIRST_SEED LAST_SEED [WORKERS]
# 810000-810047: validation layouts (tall red and orange bottles, green caps). 900000-900099: locked layouts (green caps only).
source "$(dirname "$0")/env.sh"; N=${5:-8}; SOCK=$(mktemp -u /tmp/yam_XXXXXX); LOG="$ROOT/out/eval_$2"; mkdir -p "$LOG"; rm -f "$LOG"/*.log
python "$ROOT/learning/serve.py" "$1" "$SOCK" > "$LOG/serve.log" 2>&1 & SERVER=$!; trap 'kill $SERVER 2>/dev/null' EXIT
for _ in $(seq 120); do [ -S "$SOCK" ] && break; sleep 1; done; [ -S "$SOCK" ] || { cat "$LOG/serve.log"; exit 1; }
W=(); for i in $(seq 0 $((N-1))); do python "$ROOT/sim/evaluate.py" "$2" "$SOCK" $(seq $(($3+i)) "$N" "$4") > "$LOG/sim_$i.log" 2>&1 & W+=($!); done; wait "${W[@]}"
echo "packed $(cat "$LOG"/sim_*.log | grep '^RES' | grep -c '"success": true') of $(cat "$LOG"/sim_*.log | grep -c '^RES')"
