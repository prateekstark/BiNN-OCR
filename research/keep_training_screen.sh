#!/bin/bash
# keep_training_screen.sh WARM.pt: on the VM: small print of web pictures (prepare_screen_lines.py) without forgetting anything else. Every round
# holds the Indic languages, the European Latin ones and handwriting; --guard makes a language that got worse than WARM cost extra.
# 1. a round without the real letters, while letters_fetch.sh is still cutting them; 2. a round with them; 3. RL.
cd "$(dirname "$0")"; W=$1 L=/content/queue.log
say() { echo "$(date +%H:%M) $*" >> $L; }
train() { for i in 1 2 3 4; do python -u train_rec.py --bs 256 --amp fp16 --workers 6 --save-minutes 8 --guard $W --freeze-bn --lr 1.5e-4 --lr-latent 4e-3 --every 400e3 "${@:2}" --ckpt $1 >> $1.log 2>&1 && break; sleep 10; done; }
say "making lines"
python -u prepare_screen_lines.py --cells cells.json.gz --chars $W --n 700000 --seed 31 --out data/screen_train --val data/screen_val --jobs 8 > /content/screen.log 2>&1
python -u prepare_latin_lines.py --chars $W --n 400000 --articles 500 --more id,ms,ca,la --books /content/books.parquet --track 0.3 --seed 33 --out data/latin_print --val data/latin_val --jobs 8 > /content/latin.log 2>&1
say "round 1"; train /content/v18a --warm-start $W --anchor 0.4 --total 2.5e6 \
  --sources screen_train:0.32,latin_print:0.13,indic_print:0.09,mozhi_full:0.15:join,train13_v2:0.12,cursive_train:0.08,old_scans_train:0.06,print_train:0.04,inline_math:0.01
until grep -q LETTERSDONE /content/letters.log; do sleep 30; done
say "labels of the letters"
python -u prepare_letters.py align --raw /content/raw/loc --ckpt $W --out data/letters_loc --val data/letters_val > /content/align.log 2>&1
python -u prepare_letters.py align --raw /content/raw/nara --ckpt $W --out data/letters_nara >> /content/align.log 2>&1
python pack_data.py pack /content/letters_parts letters_loc letters_nara letters_val > /content/pack.log 2>&1
say "round 2"; train /content/v18 --warm-start /content/v18a/best.pt --anchor 0.3 --total 3.5e6 \
  --sources screen_train:0.25,letters_loc:0.13,letters_nara:0.06,cursive_train:0.07,latin_print:0.11,indic_print:0.08,mozhi_full:0.13:join,train13_v2:0.09,old_scans_train:0.05,print_train:0.02,inline_math:0.01
say "RL"; python -u train_rec_rl.py --guard $W --ckpt /content/v18/best.pt --out /content/v18rl --steps ${RL_STEPS:-16000} --every 800 --bs 48 --slack 0.003 \
  --sources screen_train:0.22,letters_loc:0.13,letters_nara:0.05,cursive_train:0.08,latin_print:0.10,indic_print:0.06,mozhi_full:0.13,train13_v2:0.12,old_scans_train:0.09,fin_tables_train:0.02 >> /content/v18rl.log 2>&1
say "queue finished"
