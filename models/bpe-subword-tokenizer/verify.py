"""Run from anywhere with the project Python. No model fitting on test examples."""

from pathlib import Path

import numpy as np

import bpe_tiny as bpe

from train_bpe import BUDGET, english, train


HERE = Path(__file__).resolve().parent


def reference(text, pairs):
    # Independent list implementation, merging in rank order, left to right.
    ids = list(text.encode())
    for i, (a, b) in enumerate(pairs, 256):
        j = 0
        while True:
            try:
                j = ids.index(a, j)
            except ValueError:
                break
            if j + 1 < len(ids) and ids[j + 1] == b:
                ids[j : j + 2] = [i]
            j += 1
        if i + 1 - 256 in (BUDGET, 256, 512):
            yield ids.copy()


def tokenizer():
    pairs = train(english("train"), 512)
    assert [tuple(map(ord, p)) for p in bpe.P] == pairs[:BUDGET]
    rows = english("test")
    edges = [
        "",
        "\0\r\n\t",
        '?!"... -- /',
        "a" * 513,
        "e\u0301 é 中文 مرحبا \U0001f40d",
        "".join(map(chr, range(256))),
    ]
    totals = np.zeros(3, dtype=int)
    for index, s in enumerate(rows + edges):
        ids = bpe.encode(s)
        assert bpe.decode(ids) == s
        refs = list(reference(s, pairs))
        assert refs[0] == ids
        if index < len(rows):
            totals += list(map(len, refs))
    size = sum(len(s.encode()) for s in rows)
    chars = sum(map(len, rows))
    print(
        f"English {len(rows)}/{len(rows)} lossless 100.0%, {len(edges)} edge cases; "
        f"{size} bytes; packed/reference ID match 100.0%"
    )
    for label, count in zip(("character", BUDGET, 256, 512), (chars, *totals)):
        print(
            f"{label}: {count} tokens, {size / count:.6f} bytes/token, {chars / count:.6f} chars/token"
        )


if __name__ == "__main__":
    for name, limit in [("bpe_tiny.py", 1500)]:
        raw = (HERE / name).read_bytes()
        assert len(raw) < limit and all(b == 10 or 32 <= b <= 126 for b in raw)
        print(name, len(raw), "bytes, printable ASCII + LF")

    tokenizer()
