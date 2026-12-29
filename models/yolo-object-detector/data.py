import gzip
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def mnist(test):
    prefix = "t10k" if test else "train"

    def load(name, offset):
        path = ROOT.parents[1] / "data/mnist" / f"{prefix}-{name}-ubyte.gz"
        return np.frombuffer(gzip.decompress(path.read_bytes()), "u1", offset=offset)

    x, y = load("images-idx3", 16).reshape(-1, 28, 28), load("labels-idx1", 8)
    assert len(x) == len(y) == (10000 if test else 60000)
    return x, y


def scenes(n, test=False, validation=False):
    digits, labels = mnist(test)
    rng = np.random.default_rng(733 if test else 114)
    order = rng.permutation(len(labels))
    if not test:
        order = order[-6000:] if validation else order[:-6000]
    ids = iter(order)
    y, x = np.mgrid[:64, :64]
    images = np.empty((n, 64, 64), "f")
    targets = np.zeros((n, 3, 3, 6), "f")
    for image, target in zip(images, targets):
        image[:] = (
            0.10
            + 0.048 * np.sin(x * 0.31 + y * 0.17 + rng.uniform(0, 6.28))
            + 0.04 * np.cos(0.38 * y)
            + rng.normal(0, 0.045, x.shape)
        )
        boxes = []
        for _ in range(rng.integers(1, 4)):
            idx = next(ids)
            s = rng.integers(20, 27)
            tile = np.asarray(Image.fromarray(digits[idx]).resize((s, s))) / 255
            v, u = np.where(tile > 0.18)
            a, b = u.min(), v.min()
            w, h = u.max() + 1 - a, v.max() + 1 - b
            for trial in range(500):
                cell = rng.integers(9)
                i, j = divmod(cell, 3)
                if target[i, j, 0]:
                    continue
                r = 3 if trial < 40 else 5
                cx, cy = 16 * (np.array([j, i]) + 1) + rng.integers(-r, r + 1, 2)
                if all(
                    abs(cx - X) >= (w + W) / 2 + 1 or abs(cy - Y) >= (h + H) / 2 + 1
                    for X, Y, W, H in boxes
                ):
                    break
            else:
                raise RuntimeError("placement failed")
            l, t = cx - w // 2, cy - h // 2
            image[t : t + h, l : l + w] += tile[b : b + h, a : a + w] * rng.uniform(
                0.78, 0.98
            )
            boxes.append((cx, cy, w, h))
            target[i, j] = 1, l + w / 2, t + h / 2, w, h, labels[idx]
    return images.clip(0, 1), targets


def documents(n, test=False):
    rng = np.random.default_rng(81 if test else 69)
    ink = np.pad(mnist(test)[0][:n], ((0, 0), (2, 2), (2, 2))) / 255
    y, x = np.mgrid[:32, :32] - 15.5

    def phase():
        return rng.uniform(0, 2 * np.pi, (n, 1, 1))

    a = phase()
    light = 0.245 + 0.185 * np.sin(0.095 * (x * np.cos(a) + y * np.sin(a)) + phase())
    texture = 0.035 * np.cos(0.84 * x + 0.41 * y + phase()) + 0.026 * np.sin(
        0.89 * y + phase()
    )
    # Smoothstep simulates high-contrast document printing before scanning.
    image = (
        light
        + texture
        + 0.58 * ink**2 * (3 - 2 * ink)
        + rng.normal(0, 0.053, ink.shape)
    )
    impulse = rng.random(ink.shape)
    image[impulse < 0.012] = 0
    image[impulse > 0.988] = 1
    return image.clip(0, 1).astype("f"), ink > 0.5
