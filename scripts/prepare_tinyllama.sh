#!/usr/bin/env bash
# Download TinyLlama 1.1B Chat (Llama-2 architecture and tokenizer, bf16 safetensors, 2.2 GB)
# and export model.bin + tokenizer.bin. Needs only numpy, sentencepiece and huggingface_hub.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL_ID=${MODEL_ID:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}

python3 -m pip install --quiet numpy sentencepiece huggingface_hub
python3 export.py "$MODEL_ID" model.bin
TOKENIZER_MODEL=$(python3 -c "from huggingface_hub import hf_hub_download as d; print(d('$MODEL_ID', 'tokenizer.model'))")
python3 export_tokenizer.py "$TOKENIZER_MODEL" tokenizer.bin
ls -lh model.bin tokenizer.bin
