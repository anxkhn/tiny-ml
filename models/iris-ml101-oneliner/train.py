from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

MODEL = Path(__file__).with_name('iris_tiny.py')
LABELS = ['setosa', 'versicolor', 'virginica']


def dataset():
    return load_iris(return_X_y=True)


def split():
    x, y = dataset()
    return train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)


def fit(x, y):
    scale = StandardScaler().fit(x)
    model = LinearDiscriminantAnalysis().fit(scale.transform(x), y)
    weights = model.coef_ / scale.scale_
    scores = np.c_[model.intercept_ - weights @ scale.mean_, weights]
    relative = scores[1:] - scores[0]
    def formula(row):
        return f'{row[0]:.3g}' + ''.join(f'{v:+.3g}*{k}' for k, v in zip('abcd', row[1:]))

    a, b = map(formula, relative)
    return f'predict=lambda x:(lambda a,b,c,d:(s:=[0,{a},{b}]).index(max(s)))(*x)'


if __name__ == '__main__':
    train, _, labels, _ = split()
    MODEL.write_bytes(fit(train, labels).encode('ascii'))
