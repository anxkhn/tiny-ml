"""Evaluate the frozen file on every official test image, one at a time."""
from pathlib import Path
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data/kmnist'



def matrix(truth, predicted):
    labels = sorted(set(map(int, truth)))
    counts = [[0] * len(labels) for _ in labels]
    for actual, guess in zip(truth, predicted, strict=True):
        counts[labels.index(int(actual))][labels.index(int(guess))] += 1
    print('True rows, predicted columns:', labels)
    for row in counts:
        print(' '.join(map(str, row)))


def main():
    raw = (HERE / 'kmnist_tiny.py').read_bytes()
    printable = all(32 <= b <= 126 for b in raw)
    print('bytes:', len(raw), 'printable ASCII:', printable)
    print('sha256:', hashlib.sha256(raw).hexdigest())
    assert printable and len(raw) < 2000
    module = {}
    exec(compile(raw, 'kmnist_tiny.py', 'exec'), module)
    x, y = [np.load(DATA / f'kmnist-test-{s}.npz')['arr_0'] for s in ('imgs','labels')]
    assert x.shape == (10000,28,28) and y.shape == (10000,)
    predictions = np.array([module['predict'](image) for image in x])
    assert predictions.shape == y.shape
    matrix(y, predictions)
    correct = int((predictions == y).sum())
    print(f'KMNIST: {correct}/10000 ({correct/100:.2f}%)')
    assert correct >= 9000, 'Below target'


if __name__ == '__main__':
    main()
