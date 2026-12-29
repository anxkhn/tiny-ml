import gzip
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
# Original IDX files from https://storage.googleapis.com/cvdf-datasets/mnist/
DATA = HERE.parents[1] / 'data/mnist'
CHECKSUMS = {
    'train-images-idx3-ubyte.gz': 'f68b3c2dcbeaaa9fbdd348bbdeb94873',
    'train-labels-idx1-ubyte.gz': 'd53e105ee54ea40749a09fcbcd1e9432',
    't10k-images-idx3-ubyte.gz': '9fb629c4189551a2d022fa330f9573f3',
    't10k-labels-idx1-ubyte.gz': 'ec29112dd5afa0611ce80d1b7f02629c',
}
ASCII = np.arange(32, 127, dtype=np.int64)
BOOK = ASCII[:, None] ** np.arange(11, 21, dtype=np.int64)


def load(split, n):
    def read(suffix, offset):
        name = f'{split}-{suffix}.gz'
        raw = (DATA / name).read_bytes()
        assert hashlib.md5(raw).hexdigest() == CHECKSUMS[name]
        return np.frombuffer(gzip.decompress(raw), np.uint8, offset=offset)

    return (read('images-idx3-ubyte', 16).reshape(n, 28, 28),
            read('labels-idx1-ubyte', 8).reshape(n))


def features(images):
    # Keep the batch axis out of both derivatives and the inverse transform.
    out = np.empty((len(images), 57))
    for i in range(0, len(images), 64):
        x = images[i:i + 64].astype(float)
        g = np.stack(np.gradient(x, axis=(1, 2)), axis=1)
        h = np.stack(np.gradient(g, axis=(1, 2, 3)), axis=1)
        f = np.fft.irfftn(x[:, None, None] * h, axes=(1, 2, 3, 4))
        corner = f[:, :, :, :3, :4].transpose(0, 4, 3, 2, 1)
        out[i:i + 64] = corner.reshape(len(x), -1)[:, :57]
    return out


def search(x, y):
    """Stochastic paired coordinate ascent with a temporary free bias."""
    rng = np.random.default_rng(154)
    # Exclude bytes that would need escaping in the double-quoted literal.
    allowed = np.flatnonzero((ASCII != 34) & (ASCII != 92))
    # Negate for argmax. A class-independent offset has no effect on rankings.
    w = -BOOK.astype(np.float32)[allowed] / 2.0**63
    w -= w.mean(1, keepdims=True)
    state = np.full(57, np.flatnonzero(ASCII[allowed] == ord('@'))[0])
    assert not w[state].any()

    # Positive rescaling makes the first three columns nearly (-.5, .25, .25).
    # Use them to encode the bias, then refine with the actual features.
    assert np.all(x[:, 0] < 0)
    x = (x / (-2 * x[:, :1])).astype(np.float32)
    mean = x.mean(0)
    x -= mean
    bias = np.zeros(10, dtype=np.float32)
    best = -1
    for step in range(2000):
        if step in (900, 1200):
            state = best_state.copy()
            bias.fill(0)
        if step == 900:
            x += mean
        n = 2048 if step < 300 else (4096 if step < 1200 else 8192)
        ids = rng.integers(len(x), size=n)
        a, b = x[ids], y[ids]
        # Sharpen the softmax and gradually downweight very hard examples.
        scale = min(18, 5 + step / 20) if step < 1200 else 23
        scores = (a @ w[state] + bias) * scale
        scores -= scores.max(1, keepdims=True)
        p = np.exp(scores)
        p /= p.sum(1, keepdims=True)
        power = min(0.5, 0.01 + step / 1200)
        quality = p[np.arange(n), b] ** power
        curv = (1 - (p * p).sum(1)) * (scale / 9) * quality
        p[np.arange(n), b] -= 1
        p *= quality[:, None]
        if step < 900:
            bias -= p.mean(0)
        # Rank all pairs involving j by a quadratic approximation. Vary the
        # curvature in the last pass to propose larger changes as well.
        grad = a.T @ p
        gram = (a.T * curv) @ a
        if step >= 1200:
            gram *= rng.uniform(0.25, 0.85)
        delta = w - w[state, None]
        cost = np.einsum('ik,ijk->ij', grad, delta)
        cost += 0.5 * gram.diagonal()[:, None] * (delta**2).sum(2)
        j = rng.integers(3, 57)
        pair = cost[j] + cost[:, :, None] + gram[:, j, None, None] * (delta @ delta[j].T)
        pair[:, :, state[j]] = np.inf
        pair[j] = np.inf
        pair[:3] = np.inf
        k, u, v = np.unravel_index(np.argpartition(pair.ravel(), 8)[:8], pair.shape)

        # Check the best eight proposals on the same minibatch.
        change = a[:, None, k] * delta[k, u].T + a[:, j, None, None] * delta[j, v].T
        trial = scores[:, :, None] + scale * change
        trial -= trial.max(1, keepdims=True)
        logp = trial[np.arange(n), b] - np.log(np.exp(trial).sum(1))
        reward = np.exp(power * logp).mean(0)
        i = reward.argmax()
        if reward[i] > quality.mean():
            state[j], state[k[i]] = v[i], u[i]

        # Only a complete byte string scored on all training images can win.
        if step >= 400 and step % 10 == 0:
            trial_state = state.copy()
            if step < 900:
                d = bias - mean @ w[state]
                offsets = -0.5 * w[:, None, None] + 0.25 * (w[:, None] + w)
                dist = ((offsets - d) ** 2).sum(-1)
                trial_state[:3] = np.unravel_index(dist.argmin(), dist.shape)
            full = x + mean if step < 900 else x
            acc = ((full @ w[trial_state]).argmax(1) == y).mean()
            if acc > best:
                best, best_state = acc, trial_state
    return bytes(ASCII[allowed[best_state]].tolist())


def predict(x, key):
    return (x @ BOOK[np.frombuffer(key, np.uint8) - 32]).argmin(1)


if __name__ == '__main__':
    images, y = load('train', 60000)
    key = search(features(images), y)
    source = (HERE / 'cranmer.py').read_bytes()
    (HERE / 'reproduction.py').write_bytes(source.replace(source.split(b'"')[1], key))
