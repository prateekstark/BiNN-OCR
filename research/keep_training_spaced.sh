#!/bin/bash
# keep_training_spaced.sh: on the VM, after keep_training_latin.sh: letter-spaced and faint print, half of it from English books, more Indonesian,
# Malay, Catalan and Latin text. Continues from the latin RL model with fixed BatchNorm statistics, then a long RL round.
cd "$(dirname "$0")"; L=/content/queue.log W=/content/v16rl/best.pt
say() { echo "$(date +%H:%M) $*" >> $L; }
nice -n 5 python -u prepare_latin_lines.py --chars wide.pt --n 500000 --articles 500 --more id,ms,ca,la --books /content/books.parquet --track 0.6 --seed 21 --out data/spaced_print --val data/spaced_val --jobs 5 > /content/spaced.log 2>&1
while pgrep -f keep_training_latin.sh > /dev/null; do sleep 20; done
say "spaced round"
for i in 1 2 3 4; do python -u train_rec.py --bs 256 --amp fp16 --workers 6 --save-minutes 8 --ckpt /content/v17 --warm-start $W --anchor 0.3 --freeze-bn --total 5e6 --lr 1.2e-4 --lr-latent 3e-3 --every 400e3 \
  --sources spaced_print:0.17,latin_print:0.10,letters_loc:0.14,letters_nara:0.07,cursive_train:0.06,old_scans_train:0.15,print_train:0.08,train13_v2:0.09,mozhi_full:0.09:join,indic_print:0.03,fin_tables_train:0.01,inline_math:0.01 >> /content/v17.log 2>&1 && break; sleep 10; done
say "spaced RL"; python -u train_rec_rl.py --ckpt /content/v17/best.pt --out /content/v17rl --steps 24000 --every 800 --bs 48 --slack 0.003 \
  --sources spaced_print:0.12,latin_print:0.09,letters_loc:0.14,letters_nara:0.05,old_scans_train:0.17,cursive_train:0.08,print_train:0.11,train13_v2:0.11,mozhi_full:0.09,indic_print:0.03,fin_tables_train:0.01 >> /content/v17rl.log 2>&1
say "queue finished"
