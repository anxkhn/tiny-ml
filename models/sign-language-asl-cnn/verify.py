"""Run --val before freezing artifacts. The default checks all hashes before test."""

import argparse
import hashlib
import runpy

import numpy as np

from datasets_cv import HERE, load

LIMITS = {'sign_lang': 3000}



def matrix(truth, predicted):
    labels = sorted(set(map(int, truth)))
    counts = [[0] * len(labels) for _ in labels]
    for actual, guess in zip(truth, predicted, strict=True):
        counts[labels.index(int(actual))][labels.index(int(guess))] += 1
    print('True rows, predicted columns:', labels)
    for row in counts:
        print(' '.join(map(str, row)))


def verify(names, part):
    models = {}
    for name in names:
        path = HERE / (name + "_tiny.py")
        src = path.read_bytes()
        assert len(src) < LIMITS[name] and all(b == 10 or 32 <= b <= 126 for b in src)
        digest = hashlib.sha256(src).hexdigest()
        if (
            part == "test"
            and f"{digest}  {path.name}"
            not in (HERE / "locked.sha256").read_text().splitlines()
        ):
            raise ValueError(f"Unrecognized model: {path.name}")
        models[name] = runpy.run_path(str(path))["predict"], len(src)
    for name, (predict, size) in models.items():
        x, y = load(name, part)
        pred = np.concatenate([predict(x[i : i + 64]) for i in range(0, len(x), 64)])
        assert pred.shape == y.shape and np.isin(pred, np.unique(y)).all()
        matrix(y, pred)
        correct = int((pred == y).sum())
        print(
            f"{name}_tiny.py {size} bytes {part} {correct}/{len(y)} accuracy={correct / len(y):.4%}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", action="store_true")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    verify(args.names or LIMITS, "val" if args.val else "test")
