"""Train a digit classifier from mono 8 kHz signed PCM samples."""
import io
import sys
import wave
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import requests
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
SPEC = (5, 18, 3, 12)  # time blocks, bands, FFT bins per band, frames per block


def archive(name, url):
    path = HERE.parents[1] / 'data' / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        ZipFile(io.BytesIO(response.content)).close()
        path.write_bytes(response.content)
    return ZipFile(path)


def load(test=False):
    clips, labels, speakers, ids = [], [], [], []
    with archive('fsdd.zip', 'https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/26eb9aaf76e81b692f806f9140c2d2777410d7a1') as z:
        for name in sorted(z.namelist()):
            if '/recordings/' not in name or not name.endswith('.wav'):
                continue
            digit, speaker, i = Path(name).stem.split('_')
            if (int(i) < 5) != test:
                continue
            with wave.open(io.BytesIO(z.read(name))) as w:
                assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (8000, 1, 2)
                clips.append(np.frombuffer(w.readframes(w.getnframes()), '<i2'))
            labels.append(int(digit))
            speakers.append(speaker)
            ids.append(int(i))
    assert len(clips) == (300 if test else 2700)
    return clips, np.array(labels), np.array(speakers), np.array(ids)


def feature(t, bands, width, frames=12):
    n = bands * width * 2
    windows = f'x[(linspace(0,len(x)-{n},{t*frames},dtype=int)+c_[:{n}]).T]'
    a = f'abs(fft.rfft({windows}*hanning({n})))[:,1:].reshape({t},{frames},{bands},{width}).mean(3)'
    return f'a=log(1+{a}).mean(1);return (a-a.mean(1)[:,None]).ravel()'


def features(clips, spec):
    ns = {}
    exec('from numpy import *\ndef f(x):' + feature(*spec), ns)
    return np.array(list(map(ns['f'], clips)))


def fit(x, y, c=2):
    model = LogisticRegression(C=c, max_iter=1000).fit(x, y)
    return np.vstack((model.coef_.T, model.intercept_))


def quantize(x, w, base, step, seed=7):
    # Minimize squared logit error. A common shift of all class scores is free.
    z = x - x.mean(0)
    gram = z.T @ z / len(x) + .005 * np.eye(x.shape[1])
    target = w[:-1] / step
    q = np.zeros_like(target)
    rng = np.random.default_rng(seed)
    for _ in range(12):
        prev = q.copy()
        for j in rng.permutation(len(q)):
            row = q[j] + gram[j] @ (target - q) / gram[j, j]
            offsets = np.linspace(-.8, .8, 21)[:, None] + (base - 1 - row.max() - row.min()) / 2
            choices = np.clip(np.rint(row + offsets), 0, base - 1)
            q[j] = choices[(choices - row).var(1).argmin()]
        if np.array_equal(prev, q):
            break
    b = w[-1] / step + x.mean(0) @ (target - q)
    return q.astype(int), np.rint(b - b.mean()).astype(int)


def compress(x, y, w, base, steps, c):
    # Select integer weights by regularized training loss. Then try single
    # integer moves, including an intercept adjustment for each feature.
    labels = np.eye(w.shape[1])[y]
    def loss(q, b, step):
        logits = (x @ q + b) * step
        logits -= logits.max(1, keepdims=True)
        return (np.log(np.exp(logits).sum(1)).sum() - (labels * logits).sum()
                + q.var(1).sum() * q.shape[1] * step**2 / (2*c))

    candidates = [(*quantize(x, w, base, step, seed), step)
                  for step in steps for seed in (7, 19)]
    q, b, step = min(candidates, key=lambda p: loss(*p))
    moves = np.rint(x.mean(0)).astype(int)
    inputs = np.ascontiguousarray(np.c_[x - moves, np.ones(len(x))].T * step)
    truth = inputs @ labels
    squared = inputs**2
    for _ in range(20):
        logits = (x @ q + b) * step
        probs = np.exp(logits - logits.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        grad = inputs @ probs - truth
        curvature = squared @ (probs * (1-probs))
        grad[:-1] += (q - q.mean(1, keepdims=True)) * step**2 / c
        curvature[:-1] += step**2 / c
        direction = -np.sign(grad).astype(int)
        cost = .5 * curvature - abs(grad)
        cost[:-1][(q + direction[:-1] < 0) | (q + direction[:-1] >= base)] = np.inf
        start = old = loss(q, b, step)
        for j, k in zip(cost.argmin(0), range(len(b))):
            d = direction[j, k]
            trial, bias = q.copy(), b.copy()
            if j < len(q):
                trial[j, k] += d
                bias[k] -= d * moves[j]
            else:
                bias[k] += d
            new = loss(trial, bias, step)
            if new < old:
                q, b, old = trial, bias, new
        if old == start:
            break
    return q, b


def pack(q, base, count):
    values = q.T.reshape(count, -1)
    data = base ** np.arange(count) @ values
    # Each printable byte stores count digits; high multiples are discarded.
    data = (data - 32) % base**count + 32
    data[data == 39] += base**count
    raw = bytes(data.tolist())
    return f'([*{raw!r}]//{base}**c_[:{count}]%{base}).reshape({q.shape[1]},-1)'


def source(spec, q, b, base, count):
    body = feature(*spec).replace('return ', f'return ({pack(q,base,count)}@')
    return f'from numpy import *\ndef predict(x):{body}+{str(b.tolist()).replace(" ", "")}).argmax()'


def train(x, y, spec=SPEC):
    q, b = compress(x, y, fit(x, y), 4, [.4, .55, .7, .85], 2)
    return source(spec, q, b, 4, 3)


if __name__ == '__main__':
    clips, y, _, ids = load()
    if '--cv' in sys.argv:
        for frames in (12, 30):
            for width in (3, 4, 5, 6):
                spec = (5, 18, width, frames)
                x = features(clips, spec)
                for v in (ids < 12, ids % 5 == 0, ids >= 40):
                    ns = {}
                    exec(train(x[~v], y[~v], spec), ns)
                    pred = [ns['predict'](clips[j]) for j in np.flatnonzero(v)]
                    print(spec, len(pred), (pred == y[v]).mean())
    else:
        code = train(features(clips, SPEC), y)
        print('FSDD bytes:', (HERE / 'speech_999b.py').write_bytes(code.encode('ascii')))
