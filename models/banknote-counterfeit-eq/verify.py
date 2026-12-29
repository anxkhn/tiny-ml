"""Evaluate frozen files. Never run training or tune on these results."""

import banknote_tiny
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from tasks import ROOT, split, np


def score(name, pred, y):
    hits = np.count_nonzero(pred == y)
    print(f"{name}: {hits}/{len(y)} = {hits / len(y):.4%}")
    return hits / len(y)


def tables():
    x, z, y, t = split(True)
    print(
        f"Banknote: {len(x)} train, {len(t)} test, {1372 - len(x) - len(t)} duplicates removed"
    )
    scaler = StandardScaler().fit(x)
    model = LogisticRegression().fit(scaler.transform(x), y)
    for name, p in [
        ("Linear", model.predict(scaler.transform(z))),
        ("Quadratic", np.array(list(map(banknote_tiny.f, z.tolist())))),
    ]:
        acc = score(name, p, t)
        print(f"F1 (class 1): {f1_score(t, p):.6f}")
    print("Matrix", confusion_matrix(t, p).tolist())
    return acc >= 0.985


if __name__ == "__main__":
    raw = (ROOT / "banknote_tiny.py").read_bytes()
    print(len(raw), "bytes")
    assert len(raw) < 150 and all(c == 10 or 32 <= c <= 126 for c in raw)
    assert tables()
