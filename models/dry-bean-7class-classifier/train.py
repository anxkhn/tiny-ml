from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from io import BytesIO
from zipfile import ZipFile
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from hashlib import sha256
from subprocess import check_output

MODEL = Path(__file__).with_name('beans_tiny.py')
LABELS = ['BARBUNYA', 'BOMBAY', 'CALI', 'DERMASON', 'HOROZ', 'SEKER', 'SIRA']
URL = 'https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip'
SHA256 = '0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f'


def raw():
    cache = MODEL.resolve().parents[3] / 'tiny-classifiers' / 'data' / 'beans.zip'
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


def unique(rows):
    seen = {}
    for features, label in rows:
        if seen.setdefault(features, label) != label:
            raise ValueError('Conflicting labels')
    return np.array(list(seen)), np.array(list(seen.values()))


def dataset():
    with ZipFile(BytesIO(raw())) as archive:
        text = archive.read('DryBeanDataset/Dry_Bean_Dataset.arff').decode()
    rows = [line.split(',') for line in text.splitlines() if line and line[0].isdigit()]
    return unique([(tuple(map(float, r[:-1])), LABELS.index(r[-1])) for r in rows])


def split():
    x, y = dataset()
    return train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)


def fit(x, y):
    x = x[:, [2, 3, 8, 9, 10, 11, 15]]
    scale = StandardScaler().fit(x)
    model = LogisticRegression(C=10, max_iter=1000).fit(scale.transform(x), y)
    weights = model.coef_ / scale.scale_
    scores = np.c_[model.intercept_ - weights @ scale.mean_, weights]
    relative = scores[1:] - scores[0]
    rows = ','.join('[' + ','.join(f'{v:.5g}' for v in row) + ']' for row in relative)
    return ('import numpy as n;predict=lambda x:n.argmax([0,*('
            f'[{rows}]@n.r_[1,n.array(x)[[2,3,8,9,10,11,15]]])])')


if __name__ == '__main__':
    train, _, labels, _ = split()
    MODEL.write_bytes(fit(train, labels).encode('ascii'))
