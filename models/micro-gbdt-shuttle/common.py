from io import BytesIO
from pathlib import Path
from subprocess import check_output
from zipfile import ZipFile

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent


def digits(pen=False):
    if pen:
        with ZipFile(HERE / "data/pen.zip") as z:
            a = np.vstack(
                [
                    np.loadtxt(z.open("pendigits." + ext), delimiter=",")
                    for ext in ("tra", "tes")
                ]
            )
        x, y = a[:, :-1], a[:, -1].astype(int)
    else:
        x, y = load_digits(return_X_y=True)
    return train_test_split(x, y, stratify=y, random_state=42, test_size=0.2)


def shuttle(test=False):
    with ZipFile(HERE / "data/shuttle.zip") as z:
        raw = (
            z.read("shuttle.tst")
            if test
            else check_output(["gzip", "-dc"], input=z.read("shuttle.trn.Z"))
        )
    a = np.loadtxt(BytesIO(raw), dtype=int)
    return a[:, :-1], (a[:, -1] == 1).astype(int)


def export(name, source, limit=900):
    raw = source.encode("ascii")
    print(name, len(raw), flush=True)
    assert len(raw) < limit and all(c == 10 or 32 <= c <= 126 for c in raw)
    compile(raw, name, "exec")
    (HERE / (name + "_tiny.py")).write_bytes(raw)
