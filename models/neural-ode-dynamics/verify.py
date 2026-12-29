"""Run from any directory. Test the actual exported source, including quantization."""
from pathlib import Path

import numpy as np
from oscillator import STEPS, training, simulate


def load(name, limit):
    path = Path(__file__).with_name(name + '_tiny.py')
    raw = path.read_bytes()
    assert len(raw) < limit and all(c == 10 or 32 <= c <= 126 for c in raw)
    ns = {}
    exec(compile(raw, path.name, 'exec'), ns)
    print(path.name, len(raw), 'bytes')
    return ns


def r2(y, p):
    return 1 - np.sum((y-p)**2)/np.sum((y-y.mean(axis=0))**2)


def ode():
    step = load('neural_ode', 600)['step']
    seen, noisy = training()
    start = np.random.default_rng(2026).uniform(-2, 2, (64,2))
    assert set(map(tuple, start)).isdisjoint(map(tuple, seen))
    y = simulate(start, 2*STEPS)[1:]
    x = noisy[:-1].reshape(-1,2)
    w = np.linalg.lstsq(np.c_[x,np.ones(len(x))], noisy[1:].reshape(-1,2), rcond=None)[0]

    def rollout(fn):
        z = start
        out = []
        for _ in y:
            z = fn(z)
            out.append(z)
        return np.stack(out)

    def score(p):
        return r2(y.reshape(-1,2), p.reshape(-1,2))

    p = rollout(step)
    full = score(p)
    future = r2(y[STEPS:].reshape(-1,2), p[STEPS:].reshape(-1,2))
    linear = score(rollout(lambda z: z@w[:2]+w[2]))
    persistence = score(rollout(lambda z:z))
    print(f'R2={full:.9f} future={future:.9f} VAR={linear:.9f} persistence={persistence:.9f}')
    return min(full, future) >= .98 and full > max(linear, persistence)+.1



if __name__ == '__main__':
    result = ode()
    assert result
