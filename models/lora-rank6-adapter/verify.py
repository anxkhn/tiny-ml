"""Compare the frozen and adapted classifiers on MNIST."""

import numpy as np
from sklearn.metrics import confusion_matrix

from data import HERE, mnist
from lora_tiny import apply_lora


def size(name, limit):
    raw = (HERE / name).read_bytes()
    assert len(raw) < limit and all(32 <= b < 127 or b == 10 for b in raw)
    print(name, len(raw), "bytes")
    return len(raw)


def vision():
    size("lora_tiny.py", 500)
    file = HERE / "base_model.npz"
    print(file.name, file.stat().st_size, "bytes")
    with np.load(file) as archive:
        w, h, b, out, c = [v.astype(float) for v in archive.values()]
    # With zero base and identity input the result is delta @ delta.T.
    gram = apply_lora(np.zeros_like(w), np.eye(len(w)))
    assert np.linalg.matrix_rank(gram) == 6
    w.setflags(write=False)
    images, y = mnist("t10k")
    x = images[:, 2:26, 2:26].reshape(-1, 12, 2, 12, 2).mean((2, 4)) / 255
    z = np.roll(x[:, ::-1, ::-1], (2, 2), (1, 2))

    def score(name, features):
        logits = np.maximum(features.reshape(len(y), -1) @ h.T + b, 0) @ out.T + c
        if name.endswith("LoRA"):
            print(confusion_matrix(y, logits.argmax(1)))
        hits = (logits.argmax(1) == y).sum()
        print(f"{name}: {hits}/{len(y)} = {hits / len(y):.2%}")
        return hits / len(y)

    clean = score("MNIST", w @ x @ w.T)
    frozen = score("180 degrees + cyclic shift frozen", w @ z @ w.T)
    tuned = score("180 degrees + cyclic shift LoRA", apply_lora(w, z))
    print(f"gain {(tuned - frozen) * 100:.2f} percentage points")
    assert clean >= 0.95 and frozen < 0.30 and tuned >= 0.92 and tuned - frozen >= 0.65


if __name__ == "__main__":
    vision()
