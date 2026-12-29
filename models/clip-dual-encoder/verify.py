"""Run from anywhere with the project Python. No model fitting on test examples."""

import re
from pathlib import Path

import numpy as np


import clip_tiny as clip

from train_clip import captions, mnist

HERE = Path(__file__).resolve().parent

# Unseen words with familiar subword roots. No digit names or numerals.
PROMPTS = [
    "Notice its elliptical outline",
    "Notice its vertically aligned mark",
    "Notice its diagonally sloping path towards its baseplate",
    "Notice its doubled arches",
    "Notice its angled crossing",
    "Notice its rounded underside beneath flattened edges",
    "Notice its low looping flourish",
    "Notice its slanting downstroke",
    "Notice its twinned lobes",
    "Notice its long descender",
]


def words(lines):
    return set(re.findall("[a-z]+", " ".join(lines).lower()))


def vision():
    overlap = words(PROMPTS) & words(sum(captions(), []))
    assert not overlap, overlap
    x, y = mnist("t10k")
    assert len(x) == 10000
    images = clip.encode_image(x)
    texts = np.stack(list(map(clip.encode_text, PROMPTS)))
    np.testing.assert_allclose(images[0], clip.encode_image(x[0]))
    for bank in (images, texts, clip.encode_text(""), clip.encode_image(x[0] * 0)):
        np.testing.assert_allclose(np.linalg.norm(bank, axis=-1), 1)
    scores = images @ texts.T
    print(
        "Matrix",
        np.bincount(10 * y.astype(int) + scores.argmax(1), minlength=100)
        .reshape(10, 10)
        .tolist(),
    )
    correct = scores.argmax(1) == y
    print(f"image to text {correct.sum()}/{len(y)} = {correct.mean():.2%}")
    # Any image of the caption's digit is a correct match.
    hits = y[scores.argmax(0)] == np.arange(10)
    print(f"text to image full gallery {hits.sum()}/10 = {hits.mean():.2%}")
    assert hits.mean() >= 0.9
    # Randomly group one example per class. Cycle smaller classes to use every image.
    rng = np.random.default_rng(56)
    pools = [rng.permutation(np.flatnonzero(y == i)) for i in range(10)]
    ids = np.stack([np.resize(pool, max(map(len, pools))) for pool in pools], axis=1)
    hits = scores[ids].argmax(1) == np.arange(10)
    print(f"text to image ten-way {hits.sum()}/{hits.size} = {hits.mean():.4%}")
    assert correct.mean() >= 0.9 and hits.mean() >= 0.9


if __name__ == "__main__":
    for name, limit in [("clip_tiny.py", 3500)]:
        raw = (HERE / name).read_bytes()
        assert len(raw) < limit and all(b == 10 or 32 <= b <= 126 for b in raw)
        print(name, len(raw), "bytes, printable ASCII + LF")
    vision()
