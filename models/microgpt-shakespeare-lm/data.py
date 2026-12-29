import gzip
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"


def fetch(name, url, digest):
    path = DATA / name
    raw = path.read_bytes() if path.exists() else urlopen(url, timeout=60).read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected data: {path}")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    return raw


def corpus():
    text = fetch(
        "shakespeare/input.txt",
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
    ).decode("ascii")
    cut = len(text) * 9 // 10
    return text[:cut], text[cut:]


def mnist(split):
    hashes = {
        "train": (
            "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
            "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
        ),
        "t10k": (
            "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
            "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
        ),
    }

    def load(suffix, digest, offset):
        name = f"{split}-{suffix}.gz"
        raw = fetch(
            "mnist/" + name,
            "https://storage.googleapis.com/cvdf-datasets/mnist/" + name,
            digest,
        )
        return np.frombuffer(gzip.decompress(raw), "u1", offset=offset)

    image, label = hashes[split]
    x = load("images-idx3-ubyte", image, 16).reshape(-1, 28, 28)
    y = load("labels-idx1-ubyte", label, 8).astype("int64")
    assert len(x) == len(y) == (60000 if split == "train" else 10000)
    return x, y
