"""Evaluate the frozen standalone file once on Zalando's official test split."""
import base64
import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data/fashion_mnist'
URL = 'https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/'
NAMES = ('T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal',
         'Shirt', 'Sneaker', 'Bag', 'Ankle boot')


def load(name, digest, header):
    path = DATA / ('t10k-' + name + '-ubyte.gz')
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL + path.name, path)
    raw = path.read_bytes()
    if hashlib.md5(raw).hexdigest() != digest:
        raise ValueError(f'Checksum mismatch: {path}')
    data = gzip.decompress(raw)
    if not data.startswith(struct.pack('>' + 'I'*len(header), *header)):
        raise ValueError(f'Invalid IDX header: {path}')
    return np.frombuffer(data, dtype=np.uint8, offset=4*len(header)).reshape(header[1:])



def matrix(truth, predicted):
    labels = sorted(set(map(int, truth)))
    counts = [[0] * len(labels) for _ in labels]
    for actual, guess in zip(truth, predicted, strict=True):
        counts[labels.index(int(actual))][labels.index(int(guess))] += 1
    print('True rows, predicted columns:', labels)
    for row in counts:
        print(' '.join(map(str, row)))


def main():
    source = (HERE / 'fashion_tiny.py').read_bytes()
    if not all(b == 10 or 32 <= b <= 126 for b in source):
        raise ValueError('Non-printable or non-ASCII byte in source')
    print(f'Printable ASCII with LF: {len(source)} bytes')
    print('SHA256:', hashlib.sha256(source).hexdigest())
    if len(source) >= 8000:
        raise ValueError('File size target missed')
    scope = {}
    exec(compile(source, 'fashion_tiny.py', 'exec'), scope)
    print(f"Binary payload: {len(scope['d'])} bytes")
    encoded = base64.b85encode(scope['d'])
    assert encoded in source
    print(f'Base85 payload: {len(encoded)} bytes')
    predict = scope['predict']
    probe = np.random.default_rng(0).integers(256, size=(5, 28, 28), dtype='u1')
    assert np.array_equal(predict(probe), [predict(x) for x in probe])
    images = load('images-idx3', 'bef4ecab320f06d8554ea6380940ec79', (2051, 10000, 28, 28))
    labels = load('labels-idx1', 'bb300cfdad3c16e7a12a480ee83cd310', (2049, 10000))
    prediction = predict(images)
    assert prediction.shape == labels.shape
    matrix(labels, prediction)
    correct = prediction == labels
    for i, name in enumerate(NAMES):
        subset = correct[labels == i]
        print(f'{i} {name:12} {subset.sum():4}/{len(subset)} {subset.mean():.2%}')
    print(f'Official test: {correct.sum()}/{len(labels)} = {correct.mean():.2%}')
    if correct.mean() < .9:
        raise SystemExit('Accuracy target missed')


if __name__ == '__main__':
    main()
