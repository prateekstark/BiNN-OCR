#!/bin/bash
# keep_training_latin.sh WARM.pt: on the VM, after the letters round: European Latin letters and signs (widen_alphabet.py, prepare_latin_lines.py).
# Starts from the best RL model. Plain training is gentle and anchored to that model, because it undoes RL gains; then a long RL round.
cd "$(dirname "$0")"; L=/content/queue.log W=$1
say() { echo "$(date +%H:%M) $*" >> $L; }
until grep -q "done data/latin_print" /content/latin.log; do sleep 20; done
pkill -f keep_training_letters; pkill -f train_rec_rl; sleep 10
say "latin round"
for i in 1 2 3 4; do python -u train_rec.py --bs 256 --amp fp16 --workers 6 --save-minutes 8 --ckpt /content/v16 --warm-start $W --anchor 0.5 --freeze-bn --total 4.5e6 --lr 1.5e-4 --lr-latent 4e-3 --every 300e3 \
  --sources latin_print:0.22,letters_loc:0.14,letters_nara:0.07,cursive_train:0.05,old_scans_train:0.11,print_train:0.11,train13_v2:0.10,mozhi_full:0.12:join,indic_print:0.05,fin_tables_train:0.02,inline_math:0.01 >> /content/v16.log 2>&1 && break; sleep 10; done
say "latin RL"; python -u train_rec_rl.py --ckpt /content/v16/best.pt --out /content/v16rl --steps 24000 --every 800 --bs 48 --slack 0.003 \
  --sources latin_print:0.16,letters_loc:0.14,letters_nara:0.06,old_scans_train:0.15,cursive_train:0.07,print_train:0.12,train13_v2:0.12,mozhi_full:0.12,indic_print:0.04,fin_tables_train:0.02 >> /content/v16rl.log 2>&1
say "queue finished"
