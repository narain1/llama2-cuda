# llama2-cuda

Single-GPU inference for Llama-2-architecture models in C-style CUDA, with the hot paths written in inline PTX. It targets TinyLlama 1.1B (Llama 2 architecture and tokenizer, grouped-query attention) and reads the model shape from the file header. It is in the spirit of llama2.c: one header of kernels (`llama2.cuh`), one host program (`run.cu`), a fp16 weight exporter, and a self-test that checks every kernel against a plain C reference.

## Results

RTX 3090 (24 GB, 936 GB/s peak memory bandwidth), driver 580.173, CUDA 12.8, TinyLlama-1.1B-Chat-v1.0 exported to fp16:

| Check | Result |
| --- | --- |
| `./selftest` (each kernel vs C reference, 8-step end-to-end) | all pass, max relative error 1.4e-5 |
| `reference.py` (GPU logits vs a float32 numpy forward pass, 13 prompt positions) | max relative error 9.4e-7, argmax agrees at 13/13 |
| Decode throughput, batch 1 | 305 tok/s (3.28 ms/token) |

Each decoded token reads all 2.2 GB of fp16 weights once, so 3.28 ms/token is about 670 GB/s of effective bandwidth, 72% of the card's peak. Greedy output for the chat prompt "Explain what a GPU warp is in two sentences.":

> A GPU warp is a group of threads within a GPU that work together to perform computations. It is a parallel processing unit that is optimized for GPUs and is used to accelerate computationally intensive tasks such as image processing, graphics rendering, and machine learning.

(The facts are TinyLlama's; the check here is that the CUDA path reproduces the model.)

## How it works

**Weights and state.** `export.py` writes all weights as fp16 into one file. `run.cu` copies them into a single device allocation. Activations and the KV cache (`[n_layers, seq_len, kv_dim]` for K and for V) are fp32.

**Forward pass** (`forward()` in `llama2.cuh`, one token per call, about 10 kernel launches per layer):

| Kernel | What it does |
| --- | --- |
| `k_embed` | fp16 embedding row to fp32 (`cvt.f32.f16`) |
| `k_rmsnorm` | One block. Sum of squares with `fma.rn.f32`, warp and block reduction with `shfl.sync.bfly`, `rsqrt.approx.ftz` |
| `k_matvec` | One warp per output row. Each lane reads 8 fp16 weights per step with a 128-bit read-only load (`ld.global.nc.v4.u32`), unpacks them with `cvt.f32.f16`, and accumulates with `fma.rn.f32`. An `add` flag fuses the residual add for `wo` and `w2`. |
| `k_swiglu` | Gate and up projections in one kernel: `silu(W1 x) * (W3 x)`, sigmoid via `ex2.approx` and `rcp.approx` |
| `k_rope_kv` | Rotary embedding in Hugging Face's `rotate_half` layout on q and k, and writes k and v into the cache at `pos` |
| `k_attention` | One block of 256 threads per query head. A warp per timestep computes the scores, a block-wide max and sum compute the softmax, and 4 groups of 64 threads accumulate the weighted values. GQA maps query head `h` to KV head `h / (n_heads / n_kv_heads)`. |

The host does tokenization (SentencePiece BPE merges, the same algorithm as llama2.c, with byte fallback) and sampling: greedy at `-t 0`, otherwise temperature with top-p. Generation stops at BOS/EOS or after `-n` positions.

**Constraints checked at load time:** head_dim must be 64, and `dim` and `hidden_dim` must be multiples of 256. TinyLlama 1.1B meets both: dim 2048, hidden 5632, 22 layers, 32 query heads, 4 KV heads, vocab 32000.

## Build and run

Requires the CUDA toolkit and an NVIDIA GPU with about 3 GB of free memory for TinyLlama (2.2 GB of fp16 weights plus a 92 MB KV cache at seq_len 2048).

```sh
make ARCH=sm_86            # sm_80 for A100, sm_89 for RTX 4090, sm_90 for H100
./selftest                 # kernel unit tests + 8-step end-to-end check vs a C reference

scripts/prepare_tinyllama.sh   # pip installs numpy/sentencepiece/huggingface_hub, writes model.bin + tokenizer.bin
./run model.bin -z tokenizer.bin -i "Once upon a time" -n 128 -t 0.8 -p 0.9 -s 42

# correctness against a float32 numpy forward pass of the same file
./run model.bin -z tokenizer.bin -i "The capital of France is" -l logits.bin
python reference.py model.bin logits.bin
```

`run` flags: `-z` tokenizer path, `-i` prompt, `-n` total positions (prompt + generated, capped at seq_len), `-t` temperature, `-p` top-p, `-s` seed, `-l` dump the logits at every prompt position and exit. After a warm-up pass it prints prompt time and decode tokens/s to stderr.

Other checkpoints: `python export.py <hf-model-id-or-path> model.bin` reads safetensors (F32, F16 or BF16, single or sharded) with numpy only, and works for any Hugging Face Llama-architecture model that meets the constraints above and has no `rope_scaling`, and `python export_tokenizer.py tokenizer.model tokenizer.bin` converts its SentencePiece tokenizer.

### Slurm

`slurm/run.sbatch` requests one GPU, builds for the GPU's compute capability (read from `nvidia-smi`), runs the self-test, then generates. Create `logs/` before submitting, because Slurm opens the `-o`/`-e` files before the script runs:

```sh
mkdir -p logs
PROMPT="The GPU" STEPS=256 sbatch slurm/run.sbatch
```

Edit the partition, GPU type and `module load` lines for your cluster.

## File layout

| File | Contents |
| --- | --- |
| `llama2.cuh` | PTX helpers, kernels, `Config`/`Weights`/`State`, `forward()` |
| `run.cu` | Model loading (mmap + one `cudaMemcpy`), tokenizer, sampler, generation loop |
| `selftest.cu` | C reference for each kernel at TinyLlama shapes, plus a random 2-layer GQA model compared over 8 decode steps |
| `export.py` | Hugging Face safetensors checkpoint to `model.bin` (64-byte header + fp16 tensors), numpy only |
| `reference.py` | Float32 numpy forward pass over `model.bin`, compared with logits dumped by `run -l` |
| `export_tokenizer.py` | SentencePiece `tokenizer.model` to `tokenizer.bin` (llama2.c format) |
| `scripts/prepare_tinyllama.sh` | Downloads and exports TinyLlama 1.1B |
| `slurm/run.sbatch` | Single-GPU Slurm job: build, self-test, generate |
| `Makefile` | Builds `run` and `selftest`; `make check` runs the self-test |

## Limitations

- Decode only: the prompt is fed one token at a time through the same matrix-vector kernels, with no batched prefill and no batching across requests.
- Matrix-vector kernels are bandwidth-bound by design, and weights are fp16 only (no int8/int4 quantization).
- `k_attention` is specialized to head_dim 64, and the scores for one head are held in shared memory (`(pos + 1) * 4` bytes).
- One GPU, one stream, no CUDA graphs: about 220 kernel launches per token, which is part of the gap to peak bandwidth.
- The `-ftz` and `approx` PTX instructions trade the last bits of accuracy for speed. The self-test tolerances (1e-3 to 2e-3 relative) account for this.
