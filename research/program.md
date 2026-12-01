# Recognizer autoresearch (karpathy/autoresearch style)

- `prepare.py` is fixed: data, buckets, fonts. `data/frozen_synth_v0` is never read here.
- Metric: `val_cer`, mean over languages of micro CER, greedy CTC, NFC text, unseen text and an unseen font. Lower is better.
- Target is W1A1: 1-bit weights and 1-bit activations, because only W1A1 is faster than INT8 (docs/M1.md).
  The earlier W1A8 search is kept in `results_w1a8.tsv`, `runs_w1a8/` and `loop_w1a8.log`; it is not comparable
  in cost and stopped after phase 1 and part of phase 3.
- Budget: fixed steps and batch. Every candidate fits its width so that its cost does not exceed the W1A1 conv
  baseline. Cost is MACs weighted by measured AVX2 speed: W1A1 counts 1, everything else (stem, heads, attention
  matmuls, INT8, W1A8) counts 2.4. The `macs_M` column holds this cost. Bytes are logged.
- References: INT8 and W1A8 at equal cost, so they are narrower; float at equal width with no cap. Their
  activations are float in training, which flatters them.
- Still approximate: the weight ignores normalization, softmax and cache effects, and sparse kernels for BDH.
- Binary activations are sign(x - learned shift), padded with -1. One BDH layer keeps 8-bit inputs.
- Every architecture and optimizer gets the same number of learning-rate trials.
- `loop.py` phases: noise floor; architectures; optimizers on the top 2; confirmation at 3x budget, 3 seeds.
- Crashes stay in `results.tsv`. Files `PAUSE` and `STOP` control the loop. It waits while another project's
  training runs on the GPU.

## Strong augmentation (2026-11-25, not used by the search)

- `augment.py`: GPU geometry, stroke, print and scan damage. Use `train.py --aug strong`; `--aug mild` (default) is the old one.
- `prepare_v2.py`: `train2` (64,000 new lines with style changes; `--data train2`) and `val_scan` (val lines after simulated
  scanning, code separate from `augment.py`, still synthetic). Every run now also reports `val_scan` CER in the note.
- Comparison at 2,000 steps, W1A8 RetNet (136 KB), one seed, CER on val / val_scan (`aug_ab/`): mild + train
  0.0696 / 0.0760; strong + train 0.1202 / 0.1154; strong + train2 0.1563 / 0.1469. Strong lost everywhere, except that
  strong + train2 is level on English val_scan. Training loss was also higher (0.24, 0.52, 0.79), so at this size and
  length the model underfits. Not tested: longer runs, larger models, real scans, weaker settings.
