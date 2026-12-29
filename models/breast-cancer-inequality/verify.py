"""Evaluate frozen files. Never run training or tune on these results."""

import cancer_tiny
from sklearn.metrics import confusion_matrix
from tasks import ROOT, split, np


def score(name, pred, y):
    hits = np.count_nonzero(pred == y)
    print(f"{name}: {hits}/{len(y)} = {hits / len(y):.4%}")
    return hits / len(y)


def tables():
    _, z, _, t = split(False)
    p = np.array(list(map(cancer_tiny.f, z.tolist())))
    print("Research only. Do not use for clinical diagnosis. Malignant = positive (0).")
    print("Matrix", confusion_matrix(t, p).tolist())
    tp, fn, fp, tn = confusion_matrix(t, p, labels=[0, 1]).ravel()
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    print(
        f"{tp=} {fn=} {fp=} {tn=} sensitivity={sens:.4%} specificity={spec:.4%} balanced={(sens + spec) / 2:.4%}"
    )
    cancer = score("Cancer", p, t)
    return cancer >= 0.96


if __name__ == "__main__":
    raw = (ROOT / "cancer_tiny.py").read_bytes()
    print(len(raw), "bytes")
    assert len(raw) < 200 and all(c == 10 or 32 <= c <= 126 for c in raw)
    assert tables()
