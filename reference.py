#!/usr/bin/env python3
"""Check run.cu against a float32 numpy forward pass of the same model.bin.

    ./run model.bin -z tokenizer.bin -i "The capital of France is" -l logits.bin
    python reference.py model.bin logits.bin

run.cu -l writes: int32 n_tokens, int32 vocab, n_tokens int32 token ids, then n_tokens x vocab float32
logits (one row per prompt position). This script recomputes those logits in numpy and reports the
max relative error and whether the argmax agrees at every position.
"""
import struct
import sys

import numpy as np

MAGIC = 0x5543324C


def load(path):
    h = np.fromfile(path, dtype=np.int32, count=16)
    assert h[0] == MAGIC and h[1] == 1, "bad model file"
    D, H, L, NH, NKV, V, S = (int(x) for x in h[2:9])
    theta, eps = struct.unpack("<ff", h[9:11].tobytes())
    HD, KV = D // NH, (D // NH) * NKV
    w = np.memmap(path, dtype=np.float16, mode="r", offset=64)
    shapes = [("emb", (V, D)), ("rms_att", (L, D)), ("wq", (L, D, D)), ("wk", (L, KV, D)),
              ("wv", (L, KV, D)), ("wo", (L, D, D)), ("rms_ffn", (L, D)), ("w1", (L, H, D)),
              ("w2", (L, D, H)), ("w3", (L, H, D)), ("rms_final", (D,)), ("wcls", (V, D))]
    t, off = {}, 0
    for name, shp in shapes:
        n = int(np.prod(shp))
        t[name] = w[off:off + n].reshape(shp)
        off += n
    cfg = dict(D=D, H=H, L=L, NH=NH, NKV=NKV, V=V, HD=HD, theta=theta, eps=eps)
    return cfg, t


def rmsnorm(x, w, eps):
    return x / np.sqrt(np.mean(x * x) + eps) * w.astype(np.float32)


def rope(v, pos, hd, theta):  # v: [heads, hd], HF rotate_half layout
    half = hd // 2
    freq = theta ** (-np.arange(half, dtype=np.float64) * 2 / hd)
    c, s = np.cos(pos * freq).astype(np.float32), np.sin(pos * freq).astype(np.float32)
    a, b = v[:, :half], v[:, half:]
    return np.concatenate([a * c - b * s, a * s + b * c], axis=1)


def forward_all(cfg, t, tokens):
    D, L, NH, NKV, HD = cfg["D"], cfg["L"], cfg["NH"], cfg["NKV"], cfg["HD"]
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    kc = [[] for _ in range(L)]
    vc = [[] for _ in range(L)]
    out = []
    for pos, tok in enumerate(tokens):
        x = f32(t["emb"][tok])
        for l in range(L):
            xb = rmsnorm(x, t["rms_att"][l], cfg["eps"])
            q = (f32(t["wq"][l]) @ xb).reshape(NH, HD)
            k = (f32(t["wk"][l]) @ xb).reshape(NKV, HD)
            v = (f32(t["wv"][l]) @ xb).reshape(NKV, HD)
            q, k = rope(q, pos, HD, cfg["theta"]), rope(k, pos, HD, cfg["theta"])
            kc[l].append(k)
            vc[l].append(v)
            K, Vv = np.stack(kc[l]), np.stack(vc[l])  # [T, NKV, HD]
            att = np.empty((NH, HD), dtype=np.float32)
            for h in range(NH):
                g = h // (NH // NKV)
                s = K[:, g, :] @ q[h] / np.sqrt(HD)
                p = np.exp(s - s.max())
                att[h] = (p / p.sum()) @ Vv[:, g, :]
            x = x + f32(t["wo"][l]) @ att.reshape(-1)
            xb = rmsnorm(x, t["rms_ffn"][l], cfg["eps"])
            a, b = f32(t["w1"][l]) @ xb, f32(t["w3"][l]) @ xb
            x = x + f32(t["w2"][l]) @ (a / (1 + np.exp(-a)) * b)
        out.append(f32(t["wcls"]) @ rmsnorm(x, t["rms_final"], cfg["eps"]))
    return np.stack(out)


def main(model_path, logits_path):
    cfg, t = load(model_path)
    with open(logits_path, "rb") as f:
        n, vocab = struct.unpack("<ii", f.read(8))
        tokens = np.frombuffer(f.read(4 * n), dtype=np.int32)
        gpu = np.frombuffer(f.read(4 * n * vocab), dtype=np.float32).reshape(n, vocab)
    assert vocab == cfg["V"]
    ref = forward_all(cfg, t, tokens.tolist())
    rel = np.abs(gpu - ref).max(axis=1) / np.abs(ref).max(axis=1)
    agree = (gpu.argmax(1) == ref.argmax(1))
    for i in range(n):
        print(f"pos {i:2d} token {tokens[i]:5d}  max rel err {rel[i]:.2e}  "
              f"argmax gpu {gpu[i].argmax():5d} ref {ref[i].argmax():5d}")
    ok = rel.max() < 1e-2 and agree.all()
    print(f"{'PASS' if ok else 'FAIL'}: max rel err {rel.max():.2e}, argmax agrees at {agree.sum()}/{n} positions")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
