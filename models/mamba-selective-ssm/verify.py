"""Evaluate frozen files. Never run training or tune on these results."""

import mamba_ssm_tiny
from tasks import ROOT, streams, np
from train_memory import lti


def score(name, pred, y):
    hits = np.count_nonzero(pred == y)
    print(f"{name}: {hits}/{len(y)} = {hits / len(y):.4%}")
    return hits / len(y)


def memory():
    rng = np.random.default_rng(971)
    params = np.loadtxt(ROOT / "lti.txt")
    matrix = np.zeros((4, 4), dtype=int)
    results = []
    for length in (64, 128, 256):
        x, y = streams(rng, 2000, length)
        pred = np.array(list(map(mamba_ssm_tiny.f, x.tolist())))
        acc = score(f"SSM L={length}", pred, y)
        baseline = score("LTI", lti(x, params[0], params[1:].reshape(5, 4)), y)
        matrix += np.bincount(4 * y + pred, minlength=16).reshape(4, 4)
        results.append(acc >= 0.98 and acc > baseline)
    print("Matrix", matrix.tolist())
    print("Total", matrix.trace(), matrix.sum())
    return all(results)


if __name__ == "__main__":
    raw = (ROOT / "mamba_ssm_tiny.py").read_bytes()
    print(len(raw), "bytes")
    assert len(raw) < 1000 and all(c == 10 or 32 <= c <= 126 for c in raw)
    assert memory()
