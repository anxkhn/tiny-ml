"""Score exported NumPy models, including every held-out character once."""

import numpy as np

import microgpt_tiny as g
from data import HERE, corpus


def size(name, limit):
    raw = (HERE / name).read_bytes()
    assert len(raw) < limit and all(32 <= b < 127 or b == 10 for b in raw)
    print(name, len(raw), "bytes")
    return len(raw)


def baselines(train, contexts, target, budget):
    # Back off to a smoothed distribution whenever a context is sparse.
    v = len(g.C)
    unigram = np.bincount(train)
    bi = np.bincount(train[:-1] * v + train[1:], minlength=v * v).reshape(v, v)
    tri = np.bincount((train[:-2] * v + train[1:-1]) * v + train[2:], minlength=v**3)
    i, j = contexts[:, -2:].T

    def smooth(counts, prior, strength):
        return (counts + strength * prior) / (counts.sum(-1, keepdims=True) + strength)

    p = unigram / unigram.sum()
    yield "unigram", p[target]
    yield "bigram", smooth(bi, p, 5)[j, target]

    # Give the trigram the entire source budget for binary data alone.
    # Log-counts: one byte per unigram, two bigrams per byte, then
    # most frequent trigrams as 19-bit index + 5-bit log-count.
    uni = np.rint(12 * np.log2(1 + unigram)).astype("u1")
    pairs = np.rint(np.log2(1 + bi)).astype("u1").ravel()
    assert pairs.max() < 16
    pairs = np.pad(pairs, (0, 1))
    header = uni.tobytes() + (pairs[::2] * 16 + pairs[1::2]).tobytes()
    # Store the backoff strength selected on the training prefix's last 100k.
    header += (3200).to_bytes(2, "little")
    k = (budget - len(header)) // 3
    keys = np.argsort(-tri, kind="stable")[:k]
    values = np.rint(2 * np.log2(tri[keys])).astype(int)
    assert values.max() < 32
    packed = (
        header + ((keys * 32 + values)[:, None] >> [16, 8, 0]).astype("u1").tobytes()
    )
    print("trigram payload", len(packed), "bytes, budget", budget, "bytes")
    assert 0 <= budget - len(packed) < 3
    buf = np.frombuffer(packed, "u1")
    p = np.exp2(buf[:v].astype(float) / 12) - 1
    strength = int.from_bytes(packed[len(header) - 2 : len(header)], "little")
    pairs = buf[v : len(header) - 2]
    counts = np.column_stack([pairs >> 4, pairs & 15]).ravel()[:-1].reshape(v, v)
    backoff = smooth(np.exp2(counts.astype(float)) - 1, p / p.sum(), 5)
    entries = buf[len(header) :].reshape(-1, 3) @ [65536, 256, 1]
    counts = np.zeros(v**3)
    counts[entries >> 5] = np.exp2((entries & 31) / 2)
    yield (
        "byte-budget trigram",
        smooth(counts.reshape(v, v, v), backoff, strength)[i, j, target],
    )


def language():
    budget = size("microgpt_tiny.py", 4500)
    train, test = corpus()
    assert g.C == "".join(sorted(set(train)))
    ids = np.array(list(map(g.C.index, train + test)))
    windows = np.lib.stride_tricks.sliding_window_view(ids[len(train) - 12 :], 13)
    contexts, target = windows[:, :-1], windows[:, -1]
    assert len(target) == len(test)
    print("train", len(train), "held out", len(test))
    # Each prefix must agree with its logits inside the longer sequence.
    full = g.model(contexts[:16])
    for t in range(1, 12):
        np.testing.assert_allclose(full[:, :t], g.model(contexts[:16, :t]), atol=1e-10)
    probs = np.concatenate(
        [g.s(g.model(contexts[i : i + 512])[:, -1]) for i in range(0, len(test), 512)]
    )

    def report(name, p):
        bpc = -np.log2(p).mean()
        print(f"{name}: {bpc:.9f} BPC, perplexity {2**bpc:.9f}")
        return bpc

    result = report("microGPT", probs[np.arange(len(test)), target])
    scores = [
        report(name, p)
        for name, p in baselines(ids[: len(train)], contexts, target, budget)
    ]
    np.random.seed(30)
    for prompt in ["ROMEO:\n", "To be, or "]:
        print(g.generate(prompt, 160, 0.8))
    assert result < min(scores)


if __name__ == "__main__":
    language()
