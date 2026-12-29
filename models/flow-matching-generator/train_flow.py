"""Conditional softmax flow. Each class selects a bank of tied keys and values.

For a blurred point m with noise std .07, the path variance is D=(1-t)^2+.07^2*t^2.
The Gaussian posterior logits, dropping terms common to all neurons, are
t*(x @ m - t*|m|^2/2)/D. Regress the path velocity with this inductive bias.
Only training uses the shape equations. No reference samples enter the decoder.
"""

from base64 import b85encode
from pathlib import Path
import numpy as np

SOURCE = """from numpy import *
import base64
def sample(c,n,seed=None):
 x=random.default_rng(seed).normal(size=(n,2))
 m=split(frombuffer(base64.b85decode('%s'),'b').reshape(-1,2)/60,[64,144,152])[c]
 for t in arange(64)/64:
  r=1-t;d=r*r+.0049*t*t
  a=(x@m.T-t*(m*m).sum(1)/2)*t/d
  p=exp(a-a.max(1,keepdims=True))
  x+=((p@m/p.sum(1)[:,None]-x)*r+.0049*t*x)/d/64
 return x
"""


def curve(c, u):
    if c == 0:
        a = (2 * u % 1) * np.pi
        return np.stack([np.cos(a) - 0.5, np.sin(a) - 0.25], 1) * np.where(
            u[:, None] < 0.5, 1, -1
        )
    if c == 1:
        a, r = 4 * np.pi * u, np.where(u < 0.5, 0.65, 1.65)
    if c == 2:
        a, r = np.floor(8 * u) * np.pi / 4, 1.65
    if c == 3:
        a, r = 4 * np.pi * u, 0.18 + 1.72 * u
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def target(c, n, rng):
    return curve(c, rng.random(n)) + rng.normal(0, 0.07, (n, 2))


def fit(c, k):
    import torch as T

    rng = np.random.default_rng(750 + c)
    # Initialize by averaging sorted training examples within each stratum.
    u = (np.arange(k)[:, None] + rng.random((k, 16))) / k
    initial = curve(c, u.flatten()).reshape(k, 16, 2).mean(1) + rng.normal(
        0, 0.05, (k, 2)
    )
    m = T.tensor(initial, dtype=T.float32, requires_grad=True)
    avg = m.detach().clone()
    opt = T.optim.Adam([m], lr=0.006)
    for step in range(1800):
        if step == 1200:
            opt.param_groups[0]["lr"] = 0.001
        x0 = T.randn(512, 2)
        x1 = T.tensor(target(c, 512, rng), dtype=T.float32)
        t = T.rand(512, 1)
        r = 1 - t
        x = r * x0 + t * x1
        d = r * r + 0.0049 * t * t
        a = (x @ m.T - t * m.square().sum(1) / 2) * t / d
        v = ((a.softmax(1) @ m - x) * r + 0.0049 * t * x) / d
        loss = (v - (x1 - x0)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        avg.lerp_(m.detach(), 0.02)
    q = (avg.numpy() * 60).round()
    assert abs(q).max() < 128
    return q.astype("i1")


if __name__ == "__main__":
    import torch as T

    T.set_num_threads(1)
    T.manual_seed(75)
    banks = [fit(c, k) for c, k in enumerate([64, 80, 8, 96])]
    source = SOURCE % b85encode(np.vstack(banks).tobytes()).decode()
    print(len(source))
    assert len(source) < 1000
    Path(__file__).with_name("flow_gen_tiny.py").write_text(source)
