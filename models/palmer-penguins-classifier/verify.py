from runpy import run_path

from sklearn.metrics import confusion_matrix
from train import LABELS, MODEL, fit, split


def verify():
    train, test, labels, expected = split()
    assert not set(map(tuple, train)).intersection(map(tuple, test))
    source = MODEL.read_bytes()
    assert len(source) < 200 and all(32 <= byte <= 126 for byte in source)
    assert fit(train, labels).encode('ascii') == source
    predict = run_path(str(MODEL))['predict']
    actual = [predict(row.tolist()) for row in test]
    matrix = confusion_matrix(expected, actual, labels=range(len(LABELS)))
    assert matrix.sum() == len(test)
    print(f'{len(source)} bytes, {len(train)} train, {len(test)} test, '
          f'{matrix.trace()} correct, {matrix.trace()/len(test):.2%}')
    print(matrix)
    assert matrix.tolist() == [[29, 0, 0], [0, 14, 0], [0, 0, 24]]


if __name__ == '__main__':
    verify()
