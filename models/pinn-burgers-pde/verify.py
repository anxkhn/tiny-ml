"""Run from any directory. Test the actual exported source, including quantization."""
from pathlib import Path

import numpy as np


def load(name, limit):
    path = Path(__file__).with_name(name + '_tiny.py')
    raw = path.read_bytes()
    assert len(raw) < limit and all(c == 10 or 32 <= c <= 126 for c in raw)
    ns = {}
    exec(compile(raw, path.name, 'exec'), ns)
    print(path.name, len(raw), 'bytes')
    return ns


def spectral():
    # Periodic odd extension. Dealias the quadratic flux by the 2/3 rule.
    x = np.arange(1024)/512 - 1
    k = np.arange(513)*np.pi
    h = 1/4000

    def rhs(v):
        flux = np.fft.rfft(np.fft.irfft(v)**2)
        flux[342:] = 0
        return -.5j*k*flux - (.01/np.pi)*k**2*v

    v = np.fft.rfft(-np.sin(np.pi*x))
    result = []
    for i in range(4000):
        a = rhs(v)
        b = rhs(v+h*a/2)
        c = rhs(v+h*b/2)
        v += h/6*(a+2*b+2*c+rhs(v+h*c))
        if (i+1) % 40 == 0:
            result.append(np.fft.irfft(v)[2::4])
    return x[2::4], np.arange(1,101)[:,None]/100, np.array(result)


def r2(y, p):
    return 1 - np.sum((y-p)**2)/np.sum((y-y.mean(axis=0))**2)


def burgers():
    predict = load('pinn_pde', 600)['predict']
    x, t, y = spectral()
    p = predict(x, t)
    assert p.shape == y.shape == (100,256)
    rel = np.linalg.norm(y-p)/np.linalg.norm(y)
    score = r2(y.ravel(), p.ravel())
    print(f'relative L2={rel:.9%} R2={score:.12f}')
    initial = -np.sin(np.pi*x) + np.zeros_like(y)
    baseline = np.linalg.norm(y-initial)/np.linalg.norm(y)
    print(f'Persistence L2={baseline:.9%} R2={r2(y.ravel(), initial.ravel()):.12f}')
    return rel < .02 and score >= .999



if __name__ == '__main__':
    result = burgers()
    assert result
