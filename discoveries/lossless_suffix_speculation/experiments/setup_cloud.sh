#!/bin/bash
# Rebuild the Python environment and data in a fresh cloud container (Linux, CPU only). ~10-15 minutes.
# Run from the repository root:  bash experiments/setup_cloud.sh
set -e
python3 -m venv .venv
.venv/bin/pip install -q numpy numba scipy tokenizers transformers huggingface_hub pyarrow zstandard psutil pytest safetensors torch
cp results/downloads.json /tmp/downloads_keep.json
.venv/bin/python experiments/00_download_assets.py
cp /tmp/downloads_keep.json results/downloads.json        # keep the laptop's download log
cp results/exp04a_tokenize_bpe8k.json /tmp/tok_keep.json
.venv/bin/python experiments/04d_bpe8k.py                 # 8k BPE + tokenised WikiText-103 (deterministic)
cp /tmp/tok_keep.json results/exp04a_tokenize_bpe8k.json
mkdir -p logs
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python -m pytest tests -q
