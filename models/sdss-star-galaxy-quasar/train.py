from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from hashlib import sha256
from subprocess import check_output

MODEL = Path(__file__).with_name('sdss_tiny.py')
LABELS = ['GALAXY', 'QSO', 'STAR']
URL = 'https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch?cmd=select+top+10000+p.u%2Cp.g%2Cp.r%2Cp.i%2Cp.z%2Cs.z+as+redshift%2Cs.class+from+SpecObj+s+join+PhotoObj+p+on+s.bestObjID%3Dp.objID+where+s.class+in+%28%27STAR%27%2C%27GALAXY%27%2C%27QSO%27%29+order+by+s.specObjID&format=csv'
SHA256 = '632412658ed9f3a5ede0808ffa14d7b531a28d1b2e2f92a52627c1e185e697c2'


def raw():
    cache = MODEL.resolve().parents[3] / 'tiny-classifiers' / 'data' / 'sdss.csv'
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
    lines = raw().decode().splitlines()
    rows = [line.split(',') for line in lines[2:]]
    return unique([(tuple(map(float, r[:6])), LABELS.index(r[6])) for r in rows])


def split():
    x, y = dataset()
    return train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)


def fit(x, y):
    tree = DecisionTreeClassifier(max_leaf_nodes=8, random_state=42).fit(x, y).tree_

    def emit(i):
        left, right = tree.children_left[i], tree.children_right[i]
        if left == -1:
            return str(tree.value[i].argmax())
        return f'({emit(left)} if x[{tree.feature[i]}]<={tree.threshold[i]:.5g} else {emit(right)})'

    return 'predict=lambda x:' + emit(0)


if __name__ == '__main__':
    train, _, labels, _ = split()
    MODEL.write_bytes(fit(train, labels).encode('ascii'))
