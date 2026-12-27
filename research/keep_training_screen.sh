#!/bin/bash
# keep_training_screen.sh WARM.pt: on the VM: small print of web pictures (prepare_screen_lines.py), plain training from the shipped model with
# fixed BatchNorm statistics and an anchor on everything else, then an RL round. Needs cells.json.gz beside the scripts.
cd "$(dirname "$0")"; W=$1 L=/content/queue.log
say() { echo "$(date +%H:%M) $*" >> $L; }
say "making screen lines"
python -u prepare_screen_lines.py --cells cells.json.gz --chars $W --n 900000 --seed 31 --out data/screen_train --val data/screen_val --jobs 8 > /content/screen.log 2>&1
say "screen round"
for i in 1 2 3 4; do python -u train_rec.py --bs 256 --amp fp16 --workers 6 --save-minutes 8 --ckpt /content/v18 --warm-start $W --anchor 0.4 --freeze-bn --free screen --total ${LINES_TOTAL:-6e6} --lr 1.5e-4 --lr-latent 4e-3 --every 400e3 \
  --sources screen_train:0.40,old_scans_train:0.14,print_train:0.12,train13_v2:0.10,mozhi_full:0.13:join,indic_print:0.04,cursive_train:0.05,fin_tables_train:0.01,inline_math:0.01 >> /content/v18.log 2>&1 && break; sleep 10; done
say "screen RL"; python -u train_rec_rl.py --ckpt /content/v18/best.pt --out /content/v18rl --steps ${RL_STEPS:-14000} --every 700 --bs 48 --slack 0.003 \
  --sources screen_train:0.34,old_scans_train:0.17,print_train:0.12,cursive_train:0.07,train13_v2:0.12,mozhi_full:0.12,indic_print:0.04,fin_tables_train:0.02 >> /content/v18rl.log 2>&1
say "queue finished"
