"""Run from any directory. The predictor accepts grayscale floats in [0,1]."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter
import torch
from data import documents, mnist, ROOT
from train_unet import Segment
from unet_tiny import mask


def otsu(a):
    v = (a * 255).round().astype("u1")
    hist = np.bincount(v.ravel(), minlength=256)
    w = hist.cumsum()
    m = (hist * np.arange(256)).cumsum()
    return v > np.argmax((m * w[-1] - w * m[-1]) ** 2 / np.maximum(1, w * (w[-1] - w)))


def metrics(p, t):
    tp = (p & t).sum((1, 2))
    size = p.sum((1, 2)) + t.sum((1, 2))
    return (2 * tp / size).mean(), (p == t).mean(), (tp / (size - tp)).mean()


def segmentation():
    # Select adaptive mean window and offset on train images only.
    a, b = documents(500)
    params = []
    for k in (5, 7, 9, 11, 15, 19, 23):
        diff = a - uniform_filter(a, (1, k, k))
        params.extend((metrics(diff > v, b)[0], k, v) for v in np.arange(0, 0.31, 0.01))
    _, k, v = max(params)
    x, t = documents(1000, True)
    print(f"Documents={len(t)} local window={k} offset={v:.2f}")
    model = Segment(False)
    model.load_state_dict(torch.load(ROOT / "ablation.pt", weights_only=True))
    with torch.no_grad():
        auto = torch.cat([model(a) for a in torch.tensor(x).split(64)]).numpy() > 0
    results = {
        "Otsu": np.array(list(map(otsu, x))),
        "Local": x - uniform_filter(x, (1, k, k)) > v,
        "No skips": auto,
        "U-Net": np.array(list(map(mask, x))),
    }
    scores = []
    for name, p in results.items():
        dice, acc, i = metrics(p, t)
        print(f"{name}: Dice={dice:.6%} accuracy={acc:.6%} IoU={i:.6%}")
        scores.append(dice)
    print(
        "Matrix", np.bincount((2 * t + p).ravel(), minlength=4).reshape(2, 2).tolist()
    )
    canvas = Image.new("L", (6 * 136, 6 * 136 + 22))
    for j, (name, images) in enumerate({"Input": x, **results, "Truth": t}.items()):
        ImageDraw.Draw(canvas).text((j * 136 + 4, 4), name, fill=255)
        for i, a in enumerate(images[:6]):
            im = Image.fromarray((a * 255).astype("u1")).resize(
                (132, 132), Image.Resampling.NEAREST
            )
            canvas.paste(im, (136 * j, 22 + 136 * i))
    canvas.save(ROOT / "unet_preview.png")
    return dice >= 0.92 and acc >= 0.95 and dice > max(scores[:-1])


if __name__ == "__main__":
    torch.set_num_threads(2)
    train, test = [
        mnist(t)[0].reshape(-1, 784).view("V784").ravel() for t in (False, True)
    ]
    assert not len(np.intersect1d(train, test)), "duplicate image across splits"
    for name, limit in [("unet", 1500)]:
        raw = (ROOT / (name + "_tiny.py")).read_bytes()
        print(name, len(raw), "bytes")
        assert len(raw) < limit and all(c == 10 or 32 <= c <= 126 for c in raw)
    assert segmentation()
