#!/bin/bash
# keep_training.sh LOG ARGS...: run train_rec.py (or $SCRIPT) and resume it after a crash, at most 20 times. Stops when it ends normally.
LOG=$1; shift
for i in $(seq 20); do
  ${PYTHON:-python} -u "$(dirname "$0")/${SCRIPT:-train_rec.py}" "$@" >> "$LOG" 2>&1 && exit 0
  echo "restart $i" >> "$LOG"; sleep 10
done
