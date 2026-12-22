#!/bin/bash
# Cloud container setup for the TinyStories experiments (EXP-06 and later). ~30 minutes. From the repository root:
#   bash experiments/setup_tinystories.sh
# Since 2026-12-22 03:00 UTC this builds the CLEAN data set (verbatim duplicates removed: experiments/06a0_tinystories_dedup.py).
# Token streams and indexes made before that (from the raw files) are contaminated and are deleted here.
set -e
[ -d .venv ] || bash experiments/setup_cloud.sh
mkdir -p data/tinystories logs
for f in train valid; do
  [ -s data/tinystories/TinyStories-$f.orig.txt ] || [ -s data/tinystories/TinyStories-$f.txt ] || \
    curl -sS -L -o data/tinystories/TinyStories-$f.txt "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-$f.txt"
done
if [ ! -f data/tinystories/.clean_v1 ]; then
  rm -f data/tok/ts_bpe8k_*.npy data/tok/ts_bpe8k_tokenizer.json data/tok/ts_gpt2c_*.npy data/tinystories/eval_stories.json
  rm -rf data/idx
  cp results/exp06a0_tinystories_dedup.json /tmp/ts_dedup_keep.json
  .venv/bin/python experiments/06a0_tinystories_dedup.py
  cp /tmp/ts_dedup_keep.json results/exp06a0_tinystories_dedup.json
  touch data/tinystories/.clean_v1
fi
cp results/exp06_tinystories_data.json /tmp/ts_data_keep.json
.venv/bin/python experiments/06a_tinystories_data.py            # evaluation set, 8k BPE, token streams (deterministic)
diff <(python3 -c "import json;d=json.load(open('results/exp06_tinystories_data.json'));d.pop('seconds',None);print(json.dumps(d,sort_keys=True))") \
     <(python3 -c "import json;d=json.load(open('/tmp/ts_data_keep.json'));d.pop('seconds',None);print(json.dumps(d,sort_keys=True))") \
  && echo "TinyStories CLEAN data identical to the reference" || echo "WARNING: TinyStories data differs from the committed clean reference (results/exp06_tinystories_data.json)"
cp /tmp/ts_data_keep.json results/exp06_tinystories_data.json
.venv/bin/python experiments/06c_tinystories_index_kn.py index 2e8   # successor index over the first 200M tokens of the clean stream
