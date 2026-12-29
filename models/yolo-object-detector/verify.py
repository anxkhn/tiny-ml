"""Run from any directory. The predictor accepts grayscale floats in [0,1]."""

import numpy as np
from PIL import Image, ImageDraw
from data import scenes, mnist, ROOT


from yolo_tiny import detect


def iou(a, b):
    x, y, w, h = a[:4]
    X, Y, W, H = b[:4]
    inter = max(0, min(w, W, (w + W) / 2 - abs(x - X))) * max(
        0, min(h, H, (h + H) / 2 - abs(y - Y))
    )
    return inter / (w * h + W * H - inter)


def match(truth, pred, cls=None, matrix=None):
    # Greedy one-to-one matching within each scene, descending confidence.
    scores = []
    for boxes, rows in zip(truth, pred):
        left = [a for a in boxes if cls is None or a[-1] == cls]
        for score, *p in rows:
            if cls is not None and p[-1] != cls:
                continue
            overlap, j = max(
                ((iou(p, a), j) for j, a in enumerate(left)), default=(0, -1)
            )
            hit = overlap >= 0.5
            if hit and matrix is not None and score >= 0.25:
                matrix[int(left[j][-1]), int(p[-1])] += 1
            correct = hit and left.pop(j)[-1] == p[-1]
            scores.append((score, hit, overlap, correct))
    return np.array(sorted(scores, key=lambda a: -a[0])).T


def detection():
    x, y = scenes(1000, True)
    truth = [t[t[..., 0] > 0][:, 1:] for t in y]
    pred = [detect(a) for a in x]
    counts = np.bincount(np.concatenate(truth)[:, -1].astype(int), minlength=10)
    ap = []
    for c, count in enumerate(counts):
        hit = match(truth, pred, c)[1]
        precision = hit.cumsum() / np.arange(1, len(hit) + 1)
        ap.append(np.maximum.accumulate(precision[::-1])[::-1] @ hit / count)
    matrix = np.zeros((10, 10), dtype=int)
    score, hit, overlap, correct = match(truth, pred, matrix=matrix)
    print("Matrix", matrix.tolist())
    keep = (score >= 0.25) & (hit == 1)
    assert matrix.sum() == keep.sum() and matrix.trace() == correct[keep].sum()
    print("Unmatched predictions", (score >= 0.25).sum() - keep.sum())
    print(
        f"YOLO scenes={len(x)} boxes={counts.sum()} mAP50={np.mean(ap):.6%} matched={keep.sum()} meanIoU={overlap[keep].mean():.6%} accuracy={correct[keep].mean():.6%}"
    )
    print("AP by digit:", np.round(ap, 5))
    canvas = Image.new("RGB", (4 * 224, 3 * 224 + 24))
    ImageDraw.Draw(canvas).text(
        (6, 5),
        "Cyan: ground truth     Yellow: prediction (score >= 0.25)",
        fill="white",
    )
    for i, a in enumerate(x[:12]):
        im = Image.fromarray((a * 255).astype("u1")).resize((224, 224)).convert("RGB")
        d = ImageDraw.Draw(im)
        for color, boxes in [
            ("cyan", truth[i]),
            ("yellow", [r[1:] for r in pred[i] if r[0] >= 0.25]),
        ]:
            for u, v, w, h, c in boxes:
                l, t, r, b = (
                    np.array([u - w / 2, v - h / 2, u + w / 2, v + h / 2]) * 3.5
                )
                d.rectangle((l, t, r, b), outline=color, width=2)
                d.text((l, t - 13 if color == "cyan" else b), str(int(c)), fill=color)
        canvas.paste(im, (224 * (i % 4), 24 + 224 * (i // 4)))
    canvas.save(ROOT / "yolo_preview.png")
    return np.mean(ap)


if __name__ == "__main__":
    train, test = [
        mnist(t)[0].reshape(-1, 784).view("V784").ravel() for t in (False, True)
    ]
    assert not len(np.intersect1d(train, test)), "duplicate image across splits"
    for name, limit in [("yolo", 3500)]:
        raw = (ROOT / (name + "_tiny.py")).read_bytes()
        print(name, len(raw), "bytes")
        assert len(raw) < limit and all(c == 10 or 32 <= c <= 126 for c in raw)
    assert iou([0, 0, 3, 2], [1, 0, 3, 2]) == 0.5
    ap = detection()
    assert ap >= 0.90
