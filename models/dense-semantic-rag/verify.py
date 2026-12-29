"""Run from any directory. Evaluate the frozen model."""

import re
from pathlib import Path

import numpy as np

import rag_tiny as rag
import train_rag


HERE = Path(__file__).resolve().parent


def report(label, hits):
    print(f"{label}: {sum(hits)}/{len(hits)} = {np.mean(hits):.2%}")
    return np.mean(hits)


def tokens(s):
    return re.findall("[a-z0-9]+", s.lower())


def retrieval():
    rows = train_rag.rows()
    assert rag.D == [r[0] for r in rows] and len(rows) == 30
    questions = (HERE / "questions.txt").read_text().splitlines()
    assert len(questions) == len(set(map(lambda q: tuple(tokens(q)), questions))) == 150
    train = {tuple(tokens(q)) for row in rows for q in row[1:]}
    assert not any(tuple(tokens(q)) in train for q in questions)
    gold = np.repeat(np.arange(len(rows)), 5)
    docs = list(map(tokens, rag.D))
    vocab = sorted(set(sum(docs, [])))
    tf = np.array([[d.count(t) for t in vocab] for d in docs])
    df = (tf > 0).sum(0)
    length = tf.sum(1, keepdims=True)
    bm = (
        np.log(1 + (len(rows) - df + 0.5) / (df + 0.5))
        * 2.5
        * tf
        / (tf + 1.5 * (0.25 + 0.75 * length / length.mean()))
    )
    idf = 1 + np.log((1 + len(rows)) / (1 + df))
    # Query normalization is constant across documents.
    cosine = tf * idf**2 / np.linalg.norm(tf * idf, axis=1, keepdims=True)
    qtf = np.array([[tokens(q).count(t) for t in vocab] for q in questions])
    zero = (qtf * tf[gold]).sum(1) == 0
    ranks = np.array([[rag.D.index(d) for d in rag.search(q)] for q in questions])
    unknown = np.array([not rag.encode(q).any() for q in questions])
    assert all(
        rag.answer(q) == (None if u else rag.D[r[0]])
        for q, r, u in zip(questions, ranks, unknown)
    )
    ranks[unknown] = -1
    for name, matrix in [("BM25", bm), ("TF-IDF", cosine)]:
        scores = qtf @ matrix.T
        target = scores[np.arange(len(gold)), gold, None]
        better = (scores > target).sum(1)
        tied = (scores == target).sum(1)
        for k in (1, 3):
            print(
                f"{name} uniform tie R@{k}: {np.clip((k - better) / tied, 0, 1).mean():.2%}"
            )
    for name, order in [
        ("dense", ranks),
        ("BM25", (-qtf @ bm.T).argsort()),
        ("TF-IDF", (-qtf @ cosine.T).argsort()),
    ]:
        for k in (1, 3):
            hit = (order[:, :k] == gold[:, None]).any(1)
            if name == "dense":
                for subset, keep in [("zero", zero), ("shared", ~zero)]:
                    print(
                        k, subset, "hits", hit[keep].sum(), "misses", (~hit[keep]).sum()
                    )
            report(f"{name} R@{k}", hit)
            report(f"{name} zero overlap R@{k}", hit[zero])
    print("Abstentions:", unknown.sum())
    print("Facts:", len(rows))
    assert (ranks[:, 0] == gold).mean() >= 0.92
    assert (ranks == gold[:, None]).any(1).mean() >= 0.96
    assert (ranks[zero, 0] == gold[zero]).mean() >= 0.90


if __name__ == "__main__":
    for module, trainer in [(rag, train_rag)]:
        data = Path(module.__file__).read_bytes()
        print(module.__name__, len(data), "bytes")
        assert data == trainer.build().encode()
        assert all(b == 10 or 32 <= b <= 126 for b in data) and len(data) < 2500

    retrieval()
