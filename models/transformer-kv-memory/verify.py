"""Evaluate frozen files. Never run training or tune on these results."""

import transformer_kv_tiny
from tasks import ROOT, associations, np


def score(name, pred, y):
    hits = np.count_nonzero(pred == y)
    print(f"{name}: {hits}/{len(y)} = {hits / len(y):.4%}")
    return hits / len(y)


def attention():
    rng = np.random.default_rng(970)
    matrix = np.zeros((8, 8), dtype=int)
    results = []
    for n in (5, 6, 7, 8):
        k, v, q, y = associations(rng, 2100, n, True)
        assert (((v - k) % 8) >= 6).all()
        x = np.column_stack((np.stack((k, v), 2).reshape(len(y), -1), q))
        keep = np.sort(np.unique(x, axis=0, return_index=True)[1])[:2000]
        assert len(keep) == 2000
        x, y = x[keep], y[keep]
        pred = np.array(list(map(transformer_kv_tiny.f, x.tolist())))
        matrix += np.bincount(8 * y + pred, minlength=64).reshape(8, 8)
        results.append(score(f"KV n={n}", pred, y) >= 0.98)
    print("Matrix", matrix.tolist())
    print("Total", matrix.trace(), matrix.sum())
    return all(results)


if __name__ == "__main__":
    raw = (ROOT / "transformer_kv_tiny.py").read_bytes()
    print(len(raw), "bytes")
    assert len(raw) < 1000 and all(c == 10 or 32 <= c <= 126 for c in raw)
    assert attention()
