import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from data import HERE, ecg


def load(name, limit):
    code = (HERE/name).read_bytes()
    print(f'{name}: {len(code)} bytes')
    assert len(code) < limit and all(c == 10 or 32 <= c <= 126 for c in code)
    ns = {}
    exec(compile(code, name, 'exec'), ns)
    return ns


from sklearn.metrics import confusion_matrix
def cardiac():
    ns = load('anomaly_ecg_tiny.py', 900)
    x, y = ecg(test=True)
    auc = roc_auc_score(y, list(map(ns['score'], x)))
    pred = list(map(ns['predict'], x))
    print(confusion_matrix(y, pred).tolist())
    f1 = f1_score(y, pred)
    print(f'ECG5000 n={len(y)}: AUROC {auc:.8f}, anomaly F1 {f1:.8f}')
    assert auc >= .95 and f1 >= .92


if __name__ == '__main__':
    cardiac()
