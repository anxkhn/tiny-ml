"""Run with NumPy, SciPy, pooch and Pillow installed. No training."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scipy.spatial import cKDTree

from train_flow import curve, target


HERE = Path(__file__).resolve().parent
N = 2000
NAMES = ["Two moons", "Concentric rings", "Eight Gaussians", "Archimedean spiral"]


def load(name, limit, fn):
    data = (HERE / name).read_bytes()
    assert len(data) < limit and all(b == 10 or 32 <= b <= 126 for b in data)
    ns = {}
    exec(data, ns)
    print(name, len(data), "bytes")
    return ns[fn], len(data)


def swd(reference, *clouds):
    # Mean empirical W1 over 256 equally spaced unoriented projections.
    theta = np.arange(256) * np.pi / 256
    axis = np.stack([np.cos(theta), np.sin(theta)])
    ref = np.sort(reference @ axis, axis=0)
    return [np.abs(np.sort(x @ axis, axis=0) - ref).mean() for x in clouds]


def coverage(c, x):
    # Nearest noiseless component within three noise standard deviations.
    # For the connected spiral, check each turn separately.
    grid = np.arange(8192) / 8192
    dist, idx = cKDTree(curve(c, grid)).query(x)
    k = 8 if c == 2 else 2
    counts = np.bincount((grid[idx[dist <= 0.21]] * k).astype(int), minlength=k)
    assert counts.min() > 0.65 * N / k and counts.sum() > 0.93 * N
    return counts


def label(im, pos, text, size=22):
    ImageDraw.Draw(im).text(
        pos, text, font=ImageFont.load_default(size=size), fill="#192936"
    )


def plot(im, pos, points, color):
    panel = Image.new("RGB", (900, 900), "#f5f6f7")
    draw = ImageDraw.Draw(panel)
    for x, y in points * [185, -185] + 450:
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
    im.paste(panel.resize((300, 300), Image.Resampling.LANCZOS), pos)


def flow():
    sample, size = load("flow_gen_tiny.py", 1000, "sample")
    im = Image.new("RGB", (1300, 1050), "white")
    print("SWD: flow / noise / Gaussian MLE | inlier counts")
    for c, name in enumerate(NAMES):
        seed = 10007 + c
        noise = np.random.default_rng(seed).normal(size=(N, 2))
        pred = sample(c, N, seed)
        ref = target(c, N, np.random.default_rng(24001 + c))
        fit = target(c, 100000, np.random.default_rng(36007 + c))
        gaussian = noise @ np.linalg.cholesky(np.cov(fit.T, bias=True)).T + fit.mean(0)
        a, b, d = swd(ref, pred, noise, gaussian)
        print(name, f"{a:.8f} / {b:.8f} / {d:.8f}", coverage(c, pred))
        assert a < min(b, d) * 0.6
        left = 26 + 316 * c
        label(im, (left, 14), name)
        for row, (cloud, color, title) in enumerate(
            zip(
                [noise, pred, ref],
                ["#97a4af", "#005eb9", "#20836e"],
                ["Noise", f"Flow, {size} bytes", "Held out"],
            )
        ):
            top = 50 + 332 * row
            plot(im, (left, top), cloud, color)
            label(im, (left, top + 303), title, 17)
    im.save(HERE / "flow_preview.png")


if __name__ == "__main__":
    flow()
