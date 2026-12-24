#!/bin/bash
# colab_start.sh SESSION WARM.pt [ROUND_DIR]   unattended: new Colab machine, data, training queue, watcher.
# ROUND_DIR (best.pt and last.pt copied by colab_watch.sh) continues an interrupted second round.
# Data parts: colab/upload/part_* and ~/.cache/binn-os-full/part_* (made with pack_data.py). Log: research/full/colab_start.log
cd "$(dirname "$0")/.." || exit 1
S=$1 WARM=$2 ROUND=$3 C=${COLAB:-$HOME/anaconda3/bin/colab} U=$HOME/.cache/binn-colab-up; exec >> research/full/colab_start.log 2>&1
say() { echo "$(date +%H:%M) $*"; }
vm() { timeout "${T:-120}" "$C" ssh -s "$S" -- "$1" 2>/dev/null; }
put() { for n in 1 2 3 4 5 6; do T=400 vm "cat > $2" < "$1"; [ "$(vm "stat -c %s $2" | tail -1)" = "$(stat -c %s "$1")" ] && return 0; sleep 5; done; say "upload failed: $1"; return 1; }
rm -rf "$U"; mkdir -p "$U/x/v14"
cp research/{prepare_mozhi_train,prepare_mozhi_full,prepare_print_lines,prepare_indic_lines,pack_data,ste_layers,augment,optim,model,data_rec,train_rec,train_rec_rl}.py research/keep_training.sh research/keep_training_queue.sh "$U/x/"
cp "$WARM" "$U/x/warm.pt"; [ -n "$ROUND" ] && cp "$ROUND"/{best,last}.pt "$U/x/v14/"
tar czf "$U/up.tgz" -C "$U/x" .; split -b 9000000 -d -a 3 "$U/up.tgz" "$U/up_"
"$C" stop -s "$S" > /dev/null 2>&1
for n in 1 2 3 4 5 6; do "$C" new -s "$S" --gpu T4 --high-mem 2>&1 | tail -2; [ "$(vm 'echo up' | tail -1)" = up ] && break; sleep 60; done
[ "$(vm 'echo up' | tail -1)" = up ] || { say "no machine"; exit 1; }
say "machine ready"; vm "mkdir -p /content/up /content/parts /content/parts2"
for f in "$U"/up_*; do put "$f" /content/up/$(basename "$f") || exit 1; done
vm "cat /content/up/up_* > /content/up.tgz"; put research/colab_setup.sh /content/colab_setup.sh || exit 1
vm "nohup setsid bash /content/colab_setup.sh > /content/setup.log 2>&1 < /dev/null & sleep 2"; say "setup running"
for f in colab/upload/part_*; do put "$f" /content/parts/$(basename "$f") || exit 1; done
for f in "$HOME"/.cache/binn-os-full/part_*; do put "$f" /content/parts2/$(basename "$f") || exit 1; done
say "data uploaded"
for n in $(seq 120); do vm "tail -1 /content/setup.log" | grep -q SETUPDONE && break; sleep 30; done
vm "cat > /content/go.sh" <<'G'
cd /content/r; for p in parts parts2; do python pack_data.py unpack /content/$p /content/r/data; done
python prepare_indic_lines.py --chars warm.pt --n 500000 --out data/indic_print --jobs 8
[ -f v14/last.pt ] && [ ! -d /content/v14 ] && cp -r v14 /content/v14
bash keep_training_queue.sh /content/r/warm.pt
G
vm "nohup setsid bash /content/go.sh > /content/go.log 2>&1 < /dev/null & sleep 2"; say "setup done; last data set and training queue started"
for n in $(seq 60); do vm "pgrep -f keep_trainin[g]_queue > /dev/null && echo RUN" | grep -q RUN && break; sleep 30; done
say "training"; exec bash research/colab_watch.sh "$S" "/content/v14 /content/v14rl" research/full 105
