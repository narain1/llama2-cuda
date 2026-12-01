#!/usr/bin/env python3
"""Convert a SentencePiece tokenizer.model to the tokenizer.bin read by run.cu (llama2.c format).

    python export_tokenizer.py tokenizer.model tokenizer.bin
"""
import struct
import sys

from sentencepiece import SentencePieceProcessor


def main(model_path: str, out_path: str) -> None:
    sp = SentencePieceProcessor(model_file=model_path)
    tokens, scores = [], []
    for i in range(sp.vocab_size()):
        t = sp.id_to_piece(i)
        if i == sp.bos_id():
            t = "\n<s>\n"
        elif i == sp.eos_id():
            t = "\n</s>\n"
        tokens.append(t.replace("\u2581", " ").encode("utf-8"))
        scores.append(sp.get_score(i))
    with open(out_path, "wb") as f:
        f.write(struct.pack("<i", max(len(t) for t in tokens)))
        for t, s in zip(tokens, scores):
            f.write(struct.pack("<fi", s, len(t)))
            f.write(t)
    print(f"wrote {out_path}: {len(tokens)} tokens")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
