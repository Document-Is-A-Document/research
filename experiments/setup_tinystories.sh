#!/bin/bash
# Cloud container setup for the TinyStories experiments (EXP-06 and later). ~25 minutes. From the repository root:
#   bash experiments/setup_tinystories.sh
set -e
[ -d .venv ] || bash experiments/setup_cloud.sh
mkdir -p data/tinystories logs
for f in TinyStories-train.txt TinyStories-valid.txt; do
  [ -s data/tinystories/$f ] || curl -sS -L -o data/tinystories/$f "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/$f"
done
cp results/exp06_tinystories_data.json /tmp/ts_data_keep.json
.venv/bin/python experiments/06a_tinystories_data.py            # evaluation set, 8k BPE, token streams (deterministic)
# the committed file is the reference: report any difference in your notes, then restore it
diff <(python3 -c "import json;d=json.load(open('results/exp06_tinystories_data.json'));d.pop('seconds',None);print(json.dumps(d,sort_keys=True))") \
     <(python3 -c "import json;d=json.load(open('/tmp/ts_data_keep.json'));d.pop('seconds',None);print(json.dumps(d,sort_keys=True))") \
  && echo "TinyStories data identical to the reference" || echo "WARNING: TinyStories data differs from the reference (see results/exp06_tinystories_data.json)"
cp /tmp/ts_data_keep.json results/exp06_tinystories_data.json
.venv/bin/python experiments/06c_tinystories_index_kn.py index 2e8   # successor index over the first 200M tokens (cached in data/idx)
