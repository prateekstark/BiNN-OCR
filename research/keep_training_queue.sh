#!/bin/bash
# keep_training_queue.sh: on the VM, after the general run in /content/v12: a specialist round on scans and cursive, then RL.
# Each stage starts from the better of its predecessors.
cd "$(dirname "$0")"; L=/content/queue.log
pick() { python - "$@" <<'P'
import sys, torch, json, os
b = min((float(torch.load(f, map_location="cpu", weights_only=False)["best"]), f) for f in sys.argv[1:] if os.path.exists(f)); print(b[1])
P
}
while [ ! -f /content/v12/final.pt ] && pgrep -f 'keep_training\.sh' > /dev/null; do sleep 20; done
echo "$(date +%H:%M) specialist from $(pick /content/v12/best.pt)" >> $L
for i in 1 2 3; do
  python -u train_rec.py --ckpt /content/v13 --warm-start /content/v12/best.pt --total 2.5e6 --bs 256 --amp fp16 --workers 6 --lr 2.5e-4 --lr-latent 1.2e-2 --every 250e3 --save-minutes 8 \
    --sources old_scans_train:0.27,cursive_train:0.18,print_train:0.21,train13_v2:0.14,mozhi_full:0.14:join,fin_tables_train:0.04,inline_math:0.02 >> /content/v13.log 2>&1 && break
  sleep 10
done
B=$(pick /content/v12/best.pt /content/v13/best.pt); echo "$(date +%H:%M) RL from $B" >> $L
python -u train_rec_rl.py --ckpt "$B" --out /content/v13rl --steps 4000 --every 250 --bs 48 \
  --sources old_scans_train:0.27,cursive_train:0.13,print_train:0.15,train13_v2:0.20,mozhi_full:0.18,fin_tables_train:0.07 >> /content/v13rl.log 2>&1
echo "$(date +%H:%M) queue finished" >> $L
