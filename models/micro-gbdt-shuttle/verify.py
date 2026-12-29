from sklearn.metrics import confusion_matrix
from importlib import import_module

import numpy as np


from sklearn.metrics import f1_score


from common import HERE, shuttle


def model(name, limit=900):
    raw = (HERE / (name + "_tiny.py")).read_bytes()
    assert len(raw) < limit and all(c == 10 or 32 <= c <= 126 for c in raw)
    print(name, len(raw), "bytes")
    return import_module(name + "_tiny")


def score(name, y, pred):
    print(confusion_matrix(y, pred).tolist())
    hits = np.count_nonzero(pred == y)
    print(
        f"{name}: {hits}/{len(y)} = {hits / len(y):.6%}, macro-F1 {f1_score(y, pred, average='macro'):.8f}"
    )
    return hits / len(y)


def main():
    t, u = shuttle(True)
    print("Statlog Shuttle: Rad Flow vs rest", len(shuttle()[0]), len(t))
    g = model("gbdt")
    accuracy = score("GBDT", u, np.array([g.predict(row) for row in t.tolist()]))
    assert accuracy >= 0.94


if __name__ == '__main__':
    main()
