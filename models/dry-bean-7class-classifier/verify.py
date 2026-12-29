from runpy import run_path

from sklearn.metrics import confusion_matrix
from train import LABELS, MODEL, fit, split


def verify():
    train, test, labels, expected = split()
    assert not set(map(tuple, train)).intersection(map(tuple, test))
    source = MODEL.read_bytes()
    assert len(source) < 500 and all(32 <= byte <= 126 for byte in source)
    assert fit(train, labels).encode('ascii') == source
    predict = run_path(str(MODEL))['predict']
    actual = [predict(row.tolist()) for row in test]
    matrix = confusion_matrix(expected, actual, labels=range(len(LABELS)))
    assert matrix.sum() == len(test)
    print(f'{len(source)} bytes, {len(train)} train, {len(test)} test, '
          f'{matrix.trace()} correct, {matrix.trace()/len(test):.2%}')
    print(matrix)
    assert matrix.tolist() == [[236, 0, 18, 0, 0, 4, 7], [0, 104, 0, 0, 0, 0, 0], [8, 0, 307, 0, 5, 2, 4], [0, 0, 0, 645, 0, 13, 51], [1, 0, 13, 5, 350, 0, 3], [8, 0, 1, 5, 0, 383, 9], [1, 0, 1, 45, 8, 12, 460]]


if __name__ == '__main__':
    verify()
