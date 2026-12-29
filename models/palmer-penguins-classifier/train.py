from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
import csv
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from hashlib import sha256
from subprocess import check_output

MODEL = Path(__file__).with_name('penguins_tiny.py')
LABELS = ['Adelie', 'Chinstrap', 'Gentoo']
URL = 'https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv'
SHA256 = 'e07636bd8af74260099ea2f8678e2eabbf35def579940cc76f67061ee16c06c1'


def raw():
    cache = MODEL.resolve().parents[3] / 'tiny-classifiers' / 'data' / 'penguins.csv'
    if cache.exists():
        data = cache.read_bytes()
    else:
        data = check_output(['curl', '-fsSL', '--max-time', '120', URL])
    if sha256(data).hexdigest() != SHA256:
        raise ValueError('Source data changed. Check the download against the original.')
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
    return data


def dataset():
    rows = csv.DictReader(raw().decode().splitlines())
    complete = [r for r in rows if all(v not in ('', 'NA') for v in r.values())]
    keys = ('bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g')
    return (np.array([[float(r[k]) for k in keys] for r in complete]),
            np.array([LABELS.index(r['species']) for r in complete]))


def split():
    x, y = dataset()
    return train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)


def fit(x, y):
    scale = StandardScaler().fit(x)
    model = LogisticRegression(C=10, max_iter=1000).fit(scale.transform(x), y)
    weights = model.coef_ / scale.scale_
    scores = np.c_[model.intercept_ - weights @ scale.mean_, weights]
    relative = scores[1:] - scores[0]
    def formula(row):
        return f'{row[0]:.4g}' + ''.join(f'{v:+.4g}*{k}' for k, v in zip('abcd', row[1:]))

    a, b = map(formula, relative)
    return f'predict=lambda x:(lambda a,b,c,d:(s:=[0,{a},{b}]).index(max(s)))(*x)'


if __name__ == '__main__':
    train, _, labels, _ = split()
    MODEL.write_bytes(fit(train, labels).encode('ascii'))
