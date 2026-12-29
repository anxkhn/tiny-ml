"""Run from any directory. Test the actual exported source, including quantization."""
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

from catalogs import kepler, pulsar
from sklearn.metrics import confusion_matrix


def load(name, limit):
    path = Path(__file__).with_name(name + '_tiny.py')
    raw = path.read_bytes()
    assert len(raw) < limit and all(c == 10 or 32 <= c <= 126 for c in raw)
    ns = {}
    exec(compile(raw, path.name, 'exec'), ns)
    print(path.name, len(raw), 'bytes')
    return ns


def classify(data, f, single=False):
    train, _, x, y = data()
    print('train', len(train))
    scores = np.array(list(map(f, x))) if single else f(x)
    assert scores.shape == y.shape and np.isfinite(scores).all()
    p = scores > 0
    print(confusion_matrix(y, p))
    acc, bal, prec, rec, f1 = [fn(y, p) for fn in (accuracy_score, balanced_accuracy_score,
                                                    precision_score, recall_score, f1_score)]
    print(f'n={len(y)} accuracy={acc:.6%} balanced={bal:.6%} precision={prec:.6%} '
          f'recall={rec:.6%} F1={f1:.6%} AUROC={roc_auc_score(y,scores):.8f}')
    return (acc >= .975 and f1 >= .87) if single else bal >= .95



if __name__ == '__main__':
    result = classify(pulsar, load('pulsar', 250)['f'], True)
    assert result
