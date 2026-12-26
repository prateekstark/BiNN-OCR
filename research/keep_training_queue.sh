#!/bin/bash
# keep_training_queue.sh WARM.pt: on the VM: a second round with more scans, cursive and printed Indic lines, then a long RL round.
# RL starts from the better of the second round and the warm start.
cd "$(dirname "$0")"; L=/content/queue.log W=$1
pick() { python - "$@" <<'P'
import sys, torch, os
b = min((float(torch.load(f, map_location="cpu", weights_only=False)["best"]), f) for f in sys.argv[1:] if os.path.exists(f)); print(b[1])
P
}
echo "$(date +%H:%M) second round from $W" >> $L
for i in 1 2 3 4; do
  python -u train_rec.py --ckpt /content/v14 --warm-start "$W" --total 8e6 --bs 256 --amp fp16 --workers 6 --lr 5e-4 --lr-latent 2.5e-2 --every 400e3 --save-minutes 8 \
    --sources train13_v2:0.12,old_scans_train:0.20,cursive_train:0.10,print_train:0.18,mozhi_full:0.17:join,indic_print:0.16,fin_tables_train:0.05,inline_math:0.02 >> /content/v14.log 2>&1 && break
  sleep 10
done
B=$(pick /content/v14/best.pt "$W"); echo "$(date +%H:%M) RL from $B" >> $L
python -u train_rec_rl.py --ckpt "$B" --out /content/v14rl --steps 16000 --every 500 --bs 48 \
  --sources old_scans_train:0.23,cursive_train:0.12,print_train:0.14,train13_v2:0.14,mozhi_full:0.18,indic_print:0.12,fin_tables_train:0.07 >> /content/v14rl.log 2>&1
echo "$(date +%H:%M) queue finished" >> $L
