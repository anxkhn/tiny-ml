from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from hashlib import sha256
from subprocess import check_output

MODEL = Path(__file__).with_name('mushroom_tiny.py')
LABELS = ['edible', 'poisonous']
URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data'
SHA256 = 'e65d082030501a3ebcbcd7c9f7c71aa9d28fdfff463bf4cf4716a3fe13ac360e'


def raw():
    cache = MODEL.resolve().parents[3] / 'tiny-classifiers' / 'data' / 'agaricus-lepiota.data'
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
    rows = [line.split(',') for line in raw().decode().splitlines()]
    return unique([(tuple(r[1:]), int(r[0] == 'p')) for r in rows])


def split():
    x, y = dataset()
    return train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)


def fit(x, y):
    poison = y == 1
    edible_odors = ''.join(np.unique(x[~poison, 4]))
    rules = [f'x[4] not in "{edible_odors}"']
    remaining = poison & np.isin(x[:, 4], list(edible_odors))
    tests = {f'x[{j}]=="{v}"': col == v for j, col in enumerate(x.T)
             for v in np.unique(col)}
    while remaining.any():
        choices = [(mask[remaining].sum(), name, mask) for name, mask in tests.items()
                   if not mask[~poison].any()]
        if not any(count for count, _, _ in choices):
            choices = []
            for name, a in tests.items():
                for other, b in tests.items():
                    match = a & b
                    if not match[~poison].any():
                        choices.append((match[remaining].sum(), name + ' and ' + other, match))
        count, rule, match = max(choices, key=lambda t: t[:2])
        if not count:
            raise ValueError('No pure rule for remaining rows')
        rules.append(rule)
        remaining &= ~match
    return 'predict=lambda x:int(' + ' or '.join(rules) + ')'


if __name__ == '__main__':
    train, _, labels, _ = split()
    MODEL.write_bytes(fit(train, labels).encode('ascii'))
