#!/bin/bash
# colab_watch.sh SESSION "REMOTE_CKPT_DIR ..." LOCAL_PARENT_DIR MIN_BALANCE   (logs are REMOTE_CKPT_DIR.log)
# Copies log and weights of a detached Colab training about every 12 minutes. Stops the session when the training has ended and its
# weights are here, or when the compute-unit balance reaches MIN_BALANCE.
# A fifth argument KEEP leaves the stopping to the caller.
# Ends with "lost" when Colab has taken the machine back; colab_start.sh then continues from the copied weights.
S=$1 DIRS=$2 P=$3 MIN=$4 C=${COLAB:-$HOME/anaconda3/bin/colab}
vm() { timeout 280 "$C" ssh -s "$S" -- "$1" 2>/dev/null; }
pull() {
  R=$1 L=$1.log D=$P/$(basename $1); mkdir -p "$D"
  vm "tail -c 200000 $L" > "$D/log.tmp" && [ -s "$D/log.tmp" ] && mv "$D/log.tmp" "$D/log.txt"
  for w in best last final; do
    z=$(vm "python - <<'P'
import torch, os
f='$R/$w.pt'
if os.path.exists(f):
    k=torch.load(f,map_location='cpu',weights_only=False); k.pop('opts',None); k.pop('opt',None); torch.save(k,'/content/pull_$w.pt'); print('SIZE',os.path.getsize('/content/pull_$w.pt'))
P" | awk '/^SIZE/{print $2}')
    [ -n "$z" ] && vm "cat /content/pull_$w.pt" > "$D/$w.tmp" && [ "$(stat -c %s "$D/$w.tmp")" = "$z" ] && mv "$D/$w.tmp" "$D/$w.pt" && echo "$(date +%H:%M) $w.pt $z" >> "$D/watch.log"
  done
}
W=$P/colab_watch.log
while sleep 60; do
  i=$((i + 1))
  alive=$(vm "pgrep -f keep_trainin[g] > /dev/null && echo RUN || echo END" | tail -1)
  if [ -z "$alive" ]; then  # connection trouble: try again, unless the machine is gone
    if "$C" usage 2>/dev/null | grep -q "Active assignments: 0"; then gone=$((gone + 1)); else gone=0; fi
    [ "$gone" -ge 3 ] && { echo "$(date +%H:%M) lost: Colab took the machine back" >> "$W"; exit 0; }
    continue
  fi
  gone=0
  b=$("$C" usage 2>/dev/null | awk '/balance/{print int($3)}')
  if [ "$alive" = END ] || { [ -n "$b" ] && [ "$b" -le "$MIN" ]; }; then
    for n in 1 2; do for d in $DIRS; do pull $d; done; done; [ "$5" = KEEP ] || "$C" stop -s "$S" >> "$W" 2>&1; echo "$(date +%H:%M) stopped: $alive, balance $b" >> "$W"; exit 0
  fi
  if [ $((i % 8)) = 1 ]; then for d in $DIRS; do pull $d; done; echo "$(date +%H:%M) balance $b" >> "$W"; fi
done
