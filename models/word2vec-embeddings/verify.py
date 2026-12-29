"""Run from any directory. Evaluate the frozen model."""

import itertools
from pathlib import Path

import numpy as np


import train_word2vec
import word2vec_tiny as w

HERE = Path(__file__).resolve().parent


def edit(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def report(label, hits):
    print(f"{label}: {sum(hits)}/{len(hits)} = {np.mean(hits):.2%}")
    return np.mean(hits)


def embeddings():
    assert w.W == sum(train_word2vec.vocabulary(), [])
    assert len(set(w.W)) == 150
    rng = np.random.default_rng(231)
    random = rng.choice([-1, 1], w.V.shape)
    lexical = -np.array([[edit(a, b) for b in w.W] for a in w.W])
    # Never use the paired word for the harder nearest-neighbor test.
    i = np.arange(len(w.W))
    for name, scores in [
        ("SGNS", w.V @ w.V.T),
        ("edit", lexical),
        ("random", random @ random.T),
    ]:
        scores[i, i] = -1000
        hits = scores.argmax(1) // 10 == i // 10
        report(name + " topic NN", hits)
        if name == "SGNS":
            assert np.mean(hits) >= 0.90
            assert all(
                row[w.W.index(w.similar(a, 1)[0])] == row.max()
                for a, row in zip(w.W, scores)
            )
        scores[i, i ^ 1] = -1000
        harder = report(
            name + " topic NN excluding mate", scores.argmax(1) // 10 == i // 10
        )
        if name == "SGNS":
            assert harder >= 0.90
    # Cross-topic only, both directions. No evaluation quadruple appears in training.
    analogies = [
        (a, a ^ 1, c, c ^ 1)
        for a, c in itertools.product(i, repeat=2)
        if a // 30 == c // 30 and a // 10 != c // 10 and a % 2 == c % 2
    ]
    for name, scores in [
        ("SGNS", w.V @ w.V.T),
        ("edit", lexical),
        ("random", random @ random.T),
    ]:
        hits = []
        for a, b, c, d in analogies:
            s = scores[b] - scores[a] + scores[c]
            s[[a, b, c]] = -1000
            guess = (
                w.analogy(w.W[a], w.W[b], w.W[c]) if name == "SGNS" else w.W[s.argmax()]
            )
            hits.append(guess == w.W[d])
        rate = report(name + " analogy", hits)
        if name == "SGNS":
            assert rate >= 0.90
    for test in [
        "man woman king queen",
        "france paris japan tokyo",
        "walk walked run ran",
    ]:
        a, b, c, d = test.split()
        assert w.analogy(a, b, c) == d


if __name__ == "__main__":
    for module, trainer in [(w, train_word2vec)]:
        data = Path(module.__file__).read_bytes()
        print(module.__name__, len(data), "bytes")
        assert data == trainer.build().encode()
        assert all(b == 10 or 32 <= b <= 126 for b in data) and len(data) < 2500
    embeddings()
