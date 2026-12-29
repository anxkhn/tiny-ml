"""Compare actual int8 exports, including the decoder in the byte budget."""

from base64 import b85encode
from pathlib import Path
import numpy as np
from scipy.datasets import ascent
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
HEADER = """from numpy import *
import base64
def render(H,W):
 y,x=ogrid[:H,:W]
 w=frombuffer(base64.b85decode('%s'),'b')/16
"""
SIREN = """ a,b,d=w[:30].reshape(3,10)
 return (124+32*sin(sin((x/W-.5)*8*a+(y/H-.5)*8*b+d)@w[30:180].reshape(10,15))@w[180:]).clip(0,255)
"""
FOURIER = """ y=y/H*8-4
 x=x/W*8-4+w[0]*y*y/16
 z=124
 for a,b,c,d in w[1:].reshape(-1,4):z=z+8*d*sin(a*x+b*y+c)
 return z.clip(0,255)
"""


def scores(x, y):
    # 11x11 Gaussian SSIM, valid pixels only.
    x, y = x.astype(float), y.astype(float)

    def g(a):
        return gaussian_filter(a, 1.5, radius=5)

    a, b = g(x), g(y)
    v = g(x * x) + g(y * y) - a * a - b * b
    s = (2 * a * b + 2.55**2) * (2 * (g(x * y) - a * b) + 7.65**2)
    s /= (a * a + b * b + 2.55**2) * (v + 7.65**2)
    return 10 * np.log10(255**2 / np.mean((x - y) ** 2)), s[5:-5, 5:-5].mean()


def fit(photo, siren):
    import torch as T

    T.manual_seed(62 if siren else 60)
    y, x = np.indices(photo.shape).reshape(2, -1) / 64 - 4
    coords = T.tensor(np.stack([x, y, x * 0 + 1], 1), dtype=T.float32)
    target = T.tensor((photo.flatten() * 1.0 - 124) / 32, dtype=T.float32)
    if siren:
        w = T.cat([T.randn(30) * 0.85, T.randn(150) * 0.55, T.randn(15) * 0.2])
    else:
        # Initialize one frequency per conjugate pair, then learn off-grid.
        f = np.fft.fft2(np.fft.fftshift(photo * 1.0 - 124)) / photo.size
        atoms = []
        for i in range(10):
            for j in range(-9 if i else 1, 10):
                z = f[i, j]
                atoms.append(
                    [j * np.pi / 4, i * np.pi / 4, np.angle(z) + np.pi / 2, abs(z) / 4]
                )
        w = T.cat(
            [
                T.zeros(1),
                T.tensor(sorted(atoms, key=lambda a: -a[3])[:50]).float().flatten(),
            ]
        )
    opt = T.optim.Adam([w.requires_grad_()], lr=0.015)
    avg = w.detach().clone()
    for step in range(6500):
        if step in (4000, 5500, 6200):
            opt.param_groups[0]["lr"] *= 0.4
        idx = T.randint(photo.size, (1024,))
        p = coords[idx]
        q = w if step < 4500 else w + ((w * 16).round() / 16 - w).detach()
        if siren:
            h = (p @ q[:30].view(3, 10)).sin()
            pred = (h @ q[30:180].view(10, 15)).sin() @ q[180:]
        else:
            a = q[1:].view(-1, 4)
            p[:, 0] += q[0] * p[:, 1].square() / 16
            pred = (p @ a[:, :3].T).sin() @ a[:, 3] / 4
        loss = (pred - target[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with T.no_grad():
            w.clamp_(-8, 7.9375)
            avg.lerp_(w, 0.05)
    q = (avg * 16).round() / 16
    if siren:
        # Refine individual integer codes after rounding on a fixed pixel subset.
        idx = T.randperm(photo.size)[:8192]

        def error():
            h = (coords[idx] @ q[:30].view(3, 10)).sin()
            return (
                ((h @ q[30:180].view(10, 15)).sin() @ q[180:] - target[idx])
                .square()
                .mean()
            )

        best = error()
        for _ in range(5):
            for i in T.randperm(len(q)):
                for delta in (-1 / 16, 1 / 16):
                    q[i] += delta
                    loss = error()
                    if loss < best and abs(q[i]) < 8:
                        best = loss
                        break
                    q[i] -= delta
    data = b85encode((q * 16).numpy().astype("i1").tobytes()).decode()
    source = HEADER % data + (SIREN if siren else FOURIER)
    if siren:
        source = source.replace("y,x=ogrid[:H,:W]", "y,x,_=ogrid[:H,:W,:1]")
    ns = {}
    exec(source, ns)
    score = scores(photo, ns["render"](512, 512))
    print("SIREN" if siren else "Fourier", len(source), score)
    assert len(source) < 500
    return score, source


if __name__ == "__main__":
    import torch as T

    T.set_num_threads(1)
    candidates = [fit(ascent(), mode) for mode in (False, True)]
    (score, source), (other, _) = sorted(candidates, reverse=True)
    assert score[1] >= other[1], "PSNR and SSIM disagree"
    (HERE / "inr_photo_tiny.py").write_text(source)
