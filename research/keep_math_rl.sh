#!/bin/bash
# keep_math_rl.sh UNIT OUT A.pt B.pt: waits for the training unit to end, then reinforcement learning on the better checkpoint.
cd "$(dirname "$0")/.."; PY=${PY:-$HOME/anaconda3/envs/starkml/bin/python}
while systemctl --user is-active -q "$1"; do sleep 60; done
mkdir -p "$2"
W=$("$PY" - "${@:3}" <<'P'
import sys, torch
print(min((float(torch.load(f, map_location="cpu", weights_only=False)["best"]), f) for f in sys.argv[1:])[1])
P
)
echo "$(date +%H:%M) reinforcement learning on $W" >> "$2/log.txt"
exec "$PY" -u research/train_math_rl.py --ckpt "$W" --out "$2" --steps 6000 --max-temp 90 >> "$2/log.txt" 2>&1
