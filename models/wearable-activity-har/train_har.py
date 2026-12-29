"""Train on UCI's 561 precomputed features. Output labels are 1 through 6."""
import io
import sys
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import GroupKFold

from train_fsdd import HERE, archive, compress, fit, pack


def load(split='train'):
    with archive('har.zip', 'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip') as outer:
        with ZipFile(io.BytesIO(outer.read('UCI HAR Dataset.zip'))) as z:
            x, y, g = [np.loadtxt(z.open(f'UCI HAR Dataset/{split}/{k}_{split}.txt'))
                       for k in ('X', 'y', 'subject')]
    assert x.shape == ((7352 if split == 'train' else 2947), 561)
    return x, y.astype(int) - 1, g


def select(x, y, n, c):
    idx = np.arange(x.shape[1])
    for size in (220, 110, 70, n):
        w = fit(x[:, idx], y, c)[:-1]
        idx = idx[np.linalg.norm(w, axis=1).argsort()[-size:]]
    return np.sort(idx)


def source(idx, q, b):
    gaps = np.diff(idx, prepend=0)
    if gaps.max() <= 94:
        data = bytes((gaps + 32).tolist())
        indices = f'cumsum(array([*{data!r}])-32)'
    else:
        indices = str(idx.tolist()).replace(' ', '')
    bias = str(b.tolist()).replace(' ', '')
    return f'from numpy import *\ndef predict(x):return 1+({pack(q,9,2)}@x[{indices}]+{bias}).argmax()'


def train(x, y, idx, c):
    z = x[:, idx]
    w = fit(z, y, c)
    q, b = compress(z, y, w, 9, [.5, .7, .9, 1.1, 1.3], c)
    code = source(idx, q, b)
    ns = {}
    exec(code, ns)
    assert np.array_equal(list(map(ns['predict'], x)), 1 + (z @ q + b).argmax(1))
    return code


if __name__ == '__main__':
    x, y, groups = load()
    if '--cv' in sys.argv:
        for tr, v in GroupKFold(4).split(x, y, groups):
            idx = select(x[tr], y[tr], 64, 1)
            for c in [1, 3, 10]:
                ns = {}
                exec(train(x[tr], y[tr], idx, c), ns)
                pred = np.array(list(map(ns['predict'], x[v])))
                print(c, (pred == y[v] + 1).mean())
    else:
        code = train(x, y, select(x, y, 64, 1), 1)
        print('HAR bytes:', (HERE / 'har_sub1kb.py').write_bytes(code.encode('ascii')))
