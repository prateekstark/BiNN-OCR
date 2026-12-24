#!/bin/bash
# colab_watch.sh SESSION REMOTE_CKPT_DIR REMOTE_LOG LOCAL_DIR MIN_BALANCE
# Copies log and weights of a detached Colab training every 30 minutes. Stops the session when the training has ended and its
# weights are here, or when the compute-unit balance reaches MIN_BALANCE.
S=$1 R=$2 L=$3 D=$4 MIN=$5 C=${COLAB:-$HOME/anaconda3/bin/colab}; mkdir -p "$D"
vm() { timeout 280 "$C" ssh -s "$S" -- "$1" 2>/dev/null; }
pull() {
  vm "tail -c 200000 $L" > "$D/log.tmp" && [ -s "$D/log.tmp" ] && mv "$D/log.tmp" "$D/log.txt"
  for w in best last; do
    n=$(vm "python - <<'P'
import torch, os
f='$R/$w.pt'
if os.path.exists(f):
    k=torch.load(f,map_location='cpu',weights_only=False); k.pop('opts',None); k.pop('opt',None); torch.save(k,'/content/pull_$w.pt'); print('SIZE',os.path.getsize('/content/pull_$w.pt'))
P" | awk '/^SIZE/{print $2}')
    [ -n "$n" ] && vm "cat /content/pull_$w.pt" > "$D/$w.tmp" && [ "$(stat -c %s "$D/$w.tmp")" = "$n" ] && mv "$D/$w.tmp" "$D/$w.pt" && echo "$(date +%H:%M) $w.pt $n" >> "$D/watch.log"
  done
}
while sleep 60; do
  i=$((i + 1))
  alive=$(vm "pgrep -f keep_trainin[g] > /dev/null && echo RUN || echo END" | tail -1)
  [ -z "$alive" ] && continue  # connection trouble: say nothing, try again
  b=$("$C" usage 2>/dev/null | awk '/balance/{print int($3)}')
  if [ "$alive" = END ] || { [ -n "$b" ] && [ "$b" -le "$MIN" ]; }; then
    pull; pull; "$C" stop -s "$S" >> "$D/watch.log" 2>&1; echo "$(date +%H:%M) stopped: $alive, balance $b" >> "$D/watch.log"; exit 0
  fi
  [ $((i % 25)) = 1 ] && pull && echo "$(date +%H:%M) balance $b" >> "$D/watch.log"
done
