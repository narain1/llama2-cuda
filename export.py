#!/usr/bin/env python3
"""Export a Hugging Face Llama-architecture checkpoint (safetensors) to the fp16 file read by run.cu.

    python export.py TinyLlama/TinyLlama-1.1B-Chat-v1.0 model.bin     # Hub id (downloads)
    python export.py /path/to/local/checkpoint model.bin              # directory with config.json

Needs only numpy and huggingface_hub (for Hub ids). Reads F32, F16 and BF16 safetensors, single file
or sharded (model.safetensors.index.json).

File layout: 64-byte header, then fp16 tensors in this order, each stacked over layers:
    tok_emb[V,D], rms_att[L,D], wq[L,D,D], wk[L,KV,D], wv[L,KV,D], wo[L,D,D], rms_ffn[L,D],
    w1[L,H,D] (gate), w2[L,D,H] (down), w3[L,H,D] (up), rms_final[D], wcls[V,D]
Header (int32 unless noted): magic 0x5543324c, version 1, dim, hidden_dim, n_layers, n_heads,
n_kv_heads, vocab_size, seq_len, rope_theta (float32), norm_eps (float32), zero padding to 64 bytes.
No weight permutation is needed: the kernels use Hugging Face's rotate_half RoPE layout.
"""
import json
import os
import struct
import sys

import numpy as np

MAGIC = 0x5543324C


class SafeTensors:
    """Minimal memory-mapped safetensors reader (no torch)."""

    def __init__(self, paths):
        self.index = {}
        for p in paths:
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            mm = np.memmap(p, dtype=np.uint8, mode="r", offset=8 + n)
            for name, info in header.items():
                if name != "__metadata__":
                    self.index[name] = (mm, info)

    def __contains__(self, name):
        return name in self.index

    def get(self, name):
        mm, info = self.index[name]
        start, end = info["data_offsets"]
        raw = mm[start:end]
        dt = info["dtype"]
        if dt == "F32":
            a = raw.view(np.float32)
        elif dt == "F16":
            a = raw.view(np.float16)
        elif dt == "BF16":  # bf16 is the top half of an fp32
            a = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            raise ValueError(f"{name}: unsupported dtype {dt}")
        return a.reshape(info["shape"]).astype(np.float16)


def resolve(model: str):
    if os.path.isdir(model):
        d = model
    else:
        from huggingface_hub import snapshot_download
        d = snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "tokenizer.model"])
    idx = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(idx):
        files = sorted(set(json.load(open(idx))["weight_map"].values()))
        paths = [os.path.join(d, f) for f in files]
    else:
        paths = [os.path.join(d, "model.safetensors")]
    return d, json.load(open(os.path.join(d, "config.json"))), paths


def main(model: str, out_path: str) -> None:
    d, cfg, paths = resolve(model)
    st = SafeTensors(paths)
    L = cfg["num_hidden_layers"]
    D, H = cfg["hidden_size"], cfg["intermediate_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg.get("num_key_value_heads", n_heads)
    V = cfg["vocab_size"]
    theta = float(cfg.get("rope_theta") or 10000.0)
    if cfg.get("rope_scaling"):
        sys.exit("rope_scaling is not supported")

    layer = "model.layers.{}."
    order = [
        ["model.embed_tokens.weight"],
        [layer + "input_layernorm.weight"],
        [layer + "self_attn.q_proj.weight"],
        [layer + "self_attn.k_proj.weight"],
        [layer + "self_attn.v_proj.weight"],
        [layer + "self_attn.o_proj.weight"],
        [layer + "post_attention_layernorm.weight"],
        [layer + "mlp.gate_proj.weight"],
        [layer + "mlp.down_proj.weight"],
        [layer + "mlp.up_proj.weight"],
        ["model.norm.weight"],
        ["lm_head.weight" if "lm_head.weight" in st else "model.embed_tokens.weight"],
    ]
    header = bytearray(struct.pack("<9i", MAGIC, 1, D, H, L, n_heads, n_kv, V,
                                   cfg["max_position_embeddings"]).ljust(64, b"\0"))
    struct.pack_into("<ff", header, 36, theta, float(cfg["rms_norm_eps"]))
    with open(out_path, "wb") as f:
        f.write(header)
        for (name,) in order:
            names = [name.format(i) for i in range(L)] if "{}" in name else [name]
            for n in names:  # one tensor at a time keeps memory use low
                f.write(np.ascontiguousarray(st.get(n)).tobytes())
    print(f"wrote {out_path} ({os.path.getsize(out_path) / 1e9:.2f} GB): dim={D} hidden={H} "
          f"layers={L} heads={n_heads} kv_heads={n_kv} vocab={V} rope_theta={theta}")
    tok = os.path.join(d, "tokenizer.model")
    if os.path.exists(tok):
        print(f"tokenizer.model: {tok}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
