#!/bin/bash
# colab_setup.sh: on a fresh Colab VM with /content/up.tgz (scripts and warm.pt): fonts, book text, real Indic words, English lines.
mkdir -p /content/r/data /content/parts /content/parts2 /content/fonts; tar xzf /content/up.tgz -C /content/r; cd /content/r
sed -i 's/ProcessPoolExecutor(4)/ProcessPoolExecutor(8)/' prepare_mozhi_full.py
apt-get install -y -qq fonts-liberation fonts-dejavu fonts-freefont-otf fonts-lmodern tex-gyre fonts-courier-prime fonts-crosextra-carlito fonts-crosextra-caladea fonts-linuxlibertine fonts-ebgaramond fonts-oldstandard fonts-cmu fonts-roboto fonts-noto-mono fonts-noto-core fonts-inconsolata > /content/apt.log 2>&1
for u in apache/specialelite/SpecialElite-Regular.ttf apache/cutivemono/CutiveMono-Regular.ttf ofl/cutive/Cutive-Regular.ttf ofl/librebaskerville/LibreBaskerville-Regular.ttf ofl/imfelldwpica/IMFePIrm28P.ttf ofl/gfsdidot/GFSDidot-Regular.ttf ofl/librecaslontext/LibreCaslonText-Regular.ttf; do
  curl -fsSL -o /content/fonts/typewriter_print_serif_$(basename $u) https://raw.githubusercontent.com/google/fonts/main/$u || echo "miss $u"; done
curl -fsSL -o /content/books.parquet https://huggingface.co/datasets/sedthh/gutenberg_english/resolve/main/data/train-00000-of-00037-f5fce855b93d2d02.parquet
python -u prepare_mozhi_full.py --per-lang 80000 > /content/mz.log 2>&1
python prepare_print_lines.py --text /content/books.parquet --chars warm.pt --n 500000 --out data/print_train --jobs 8 > /content/pl.log 2>&1
echo SETUPDONE
