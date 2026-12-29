from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

MODEL = Path(__file__).with_name('wine_tiny.py')
LABELS = ['class_0', 'class_1', 'class_2']


def dataset():
    return load_wine(return_X_y=True)


def split():
    x, y = dataset()
    return train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)


def fit(x, y):
    scale = StandardScaler().fit(x)
    model = LogisticRegression(C=1).fit(scale.transform(x), y)
    weights = model.coef_ / scale.scale_
    scores = np.c_[model.intercept_ - weights @ scale.mean_, weights]
    relative = scores[1:] - scores[0]
    # Keep fractional weights for magnesium and proline, the largest inputs.
    rows = [','.join(f'{v:.3g}' if j in (5, 13) else str(round(v))
                     for j, v in enumerate(row * 50)) for row in relative]
    return ('predict=lambda x:(s:=[0]+[sum(a*b for a,b in zip(w,[1]+x))'
            f' for w in [[{rows[0]}],[{rows[1]}]]]).index(max(s))')


if __name__ == '__main__':
    train, _, labels, _ = split()
    MODEL.write_bytes(fit(train, labels).encode('ascii'))
