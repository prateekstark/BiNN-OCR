#!/bin/bash
# letters_fetch.sh: on the VM: pages with human transcripts from allenai/olmOCR-mix-1025 (ODC-BY), cut into lines. About 1.5 h on 8 cores.
cd /content/r; U=https://huggingface.co/datasets/allenai/olmOCR-mix-1025/resolve/main; mkdir -p /content/raw /content/src data
until dpkg -s fonts-inconsolata > /dev/null 2>&1; do sleep 5; done  # colab_setup.sh holds the package lock
sleep 5; for i in 1 2 3 4 5 6; do apt-get install -y -qq cmake g++ libpng-dev libjpeg-dev poppler-utils > /content/apt2.log 2>&1 && break; sleep 20; done
tar xzf src.tgz -C /content/src && cmake -S /content/src -B /content/src/build > /content/cmake.log 2>&1 && cmake --build /content/src/build -j8 --target line_dump 2>&1 | tail -1
get() {  # NAME TABLE PARTS
  curl -sfL --retry 5 -o /content/$1.parquet $U/$2_train.parquet
  for p in $3; do mkdir -p /content/pages_$1; for i in 1 2 3; do curl -sfL --retry 5 $U/pdf_tarballs/$2_train_$p.tar.gz | tar xz -C /content/pages_$1 && break; done; done
  echo "$1: $(find /content/pages_$1 -name '*.pdf' | wc -l) pages"
  python -u prepare_letters.py dump --pages /content/pages_$1 --table /content/$1.parquet --dump /content/src/build/line_dump --model warm.binn --avoid avoid.json --out /content/raw/$1 --jobs 8
  rm -rf /content/pages_$1
}
get loc 02_loc_transcripts "00000 00001 00002 00003 00004 00005 00006"
get nara 03_national_archives "00000 00002 00004 00006 00008 00010 00012 00013"
echo LETTERSDONE
