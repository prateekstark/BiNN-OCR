#!/bin/bash
# keep_training_letters.sh WARM.pt: on the VM: real letters and typed pages. The lines are labelled with the warm model, a short round learns
# them, the better model labels them again, then a full round on all languages and an RL round.
cd "$(dirname "$0")"; L=/content/queue.log W=$1
say() { echo "$(date +%H:%M) $*" >> $L; }
label() { python -u prepare_letters.py align --raw /content/raw/loc --ckpt $1 --out data/letters_loc --val data/letters_val >> /content/align.log 2>&1
          python -u prepare_letters.py align --raw /content/raw/nara --ckpt $1 --out data/letters_nara >> /content/align.log 2>&1; }
train() { for i in 1 2 3 4; do python -u train_rec.py --bs 256 --amp fp16 --workers 6 --save-minutes 8 "${@:2}" --ckpt $1 >> $1.log 2>&1 && break; sleep 10; done; }
until grep -q LETTERSDONE /content/letters.log; do sleep 30; done
say "labels from $W"; label $W
say "short round"; train /content/v15a --warm-start $W --total 3e6 --lr 4e-4 --lr-latent 2e-2 --every 300e3 \
  --sources letters_loc:0.36,letters_nara:0.18,cursive_train:0.12,old_scans_train:0.06,print_train:0.10,train13_v2:0.07,mozhi_full:0.09:join,inline_math:0.02
say "labels again"; label /content/v15a/best.pt
say "full round"; train /content/v15 --warm-start /content/v15a/best.pt --total 7e6 --lr 4e-4 --lr-latent 2e-2 --every 400e3 \
  --sources letters_loc:0.20,letters_nara:0.11,cursive_train:0.08,old_scans_train:0.11,print_train:0.12,train13_v2:0.11,mozhi_full:0.14:join,indic_print:0.07,fin_tables_train:0.04,inline_math:0.02
say "RL"; python -u train_rec_rl.py --ckpt /content/v15/best.pt --out /content/v15rl --steps 18000 --every 600 --bs 48 \
  --sources letters_loc:0.18,letters_nara:0.08,old_scans_train:0.17,cursive_train:0.08,print_train:0.11,train13_v2:0.13,mozhi_full:0.15,indic_print:0.06,fin_tables_train:0.04 >> /content/v15rl.log 2>&1
say "queue finished"
