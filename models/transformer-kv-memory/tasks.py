from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def associations(rng, batch, n, held=False):
    # Eight keys and values. Reserve two of eight cyclic offsets per key.
    k = rng.random((batch, 8)).argsort(1)[:, :n]
    offsets = rng.integers(6, 8, k.shape) if held else rng.integers(6, size=k.shape)
    v = (k + offsets) % 8
    i = np.arange(batch), rng.integers(n, size=batch)
    return k, v, k[i], v[i]


def streams(rng, batch, length):
    tokens = rng.integers(4, size=(batch, length))
    i = np.arange(batch), rng.integers(length, size=batch)
    y = tokens[i].copy()
    tokens[i] += 4
    return tokens, y


def split(bank):
    from sklearn.model_selection import train_test_split

    if bank:
        import hashlib

        file = ROOT.parents[1] / "data/banknote.txt"
        if not file.exists():
            from urllib.request import urlretrieve

            file.parent.mkdir(exist_ok=True)
            urlretrieve(
                "https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt",
                file,
            )
        assert (
            hashlib.sha256(file.read_bytes()).hexdigest()
            == "d0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9"
        )
        data = np.loadtxt(file, delimiter=",")
        assert data.shape == (1372, 5)
        data = data[np.sort(np.unique(data, axis=0, return_index=True)[1])]
        x, y = data[:, :-1], data[:, -1].astype(int)
    else:
        from sklearn.datasets import load_breast_cancer

        x, y = load_breast_cancer(return_X_y=True)
    return train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)
