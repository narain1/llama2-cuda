#!/bin/bash
# Build, self-test and generate on one GPU of a Slurm cluster.
#   sbatch slurm/run.sbatch                      # defaults below
#   PROMPT="The GPU" STEPS=256 sbatch slurm/run.sbatch
# Adjust the partition, QoS, GPU type and module names for your cluster.
#SBATCH -J llama2-cuda
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0-00:30:00
#SBATCH -p general
#SBATCH --gres=gpu:1
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs

module load cuda 2>/dev/null || true
module load mamba 2>/dev/null || true

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
make ARCH="sm_${CC}"
./selftest

MODEL=${MODEL:-model.bin}
TOKENIZER=${TOKENIZER:-tokenizer.bin}
if [[ ! -f $MODEL || ! -f $TOKENIZER ]]; then
    echo "missing $MODEL or $TOKENIZER; run scripts/prepare_tinyllama.sh first" >&2
    exit 1
fi
./run "$MODEL" -z "$TOKENIZER" -i "${PROMPT:-Once upon a time}" -n "${STEPS:-128}" -t "${TEMP:-0.8}" -s 42
