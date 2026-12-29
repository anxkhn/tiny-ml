"""Run with --val before locking. Default: check hashes before reading test labels."""

import argparse
import hashlib
import runpy
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

import train_blood

HERE = Path(__file__).resolve().parent


def load(name, limit, val):
    source = (HERE / name).read_bytes()
    assert len(source) < limit and all(b == 10 or 32 <= b <= 126 for b in source)
    digest = hashlib.sha256(source).hexdigest()
    print(name, len(source), "bytes", digest, flush=True)
    if (
        not val
        and f"{digest}  {name}" not in (HERE / "locked.sha256").read_text().splitlines()
    ):
        raise ValueError(f"{name} differs from the locked model")
    return runpy.run_path(str(HERE / name))["predict"]


def report(name, pred, truth):
    assert pred.shape == truth.shape
    score = np.mean(pred == truth)
    print(
        f"{name}: {(pred == truth).sum()}/{len(pred)} accuracy={score:.4%} "
        f"macro-F1={f1_score(truth, pred, average='macro'):.6f}",
        flush=True,
    )
    return score


def verify(val):
    split = "val" if val else "test"
    print(
        "Official",
        split,
        "splits. BloodMNIST is a research benchmark, not a diagnostic tool.",
    )
    blood = load("bloodmnist_tiny.py", 2500, val)
    with train_blood.dataset() as data:
        images = data[split + "_images"]
        assert images.shape == (1712 if val else 3421, 28, 28, 3)
        pred = np.concatenate(
            [blood(images[i : i + 96]) for i in range(0, len(images), 96)]
        )
        print(
            "Matrix",
            np.bincount(
                8 * data[split + "_labels"].ravel().astype(int) + pred, minlength=64
            )
            .reshape(8, 8)
            .tolist(),
        )
        acc = report("BloodMNIST", pred, data[split + "_labels"].ravel())
    if not val:
        assert acc >= 0.90


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", action="store_true")
    verify(parser.parse_args().val)
