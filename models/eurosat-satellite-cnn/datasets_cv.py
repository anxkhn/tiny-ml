import hashlib
import io
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
EUROSAT_SPLITS = {
    "train": "74343d931f7c066fa3903758df478fb35d2b594520556ea9939850b232d73acc",
    "val": "df09297a6b4a4db7b3294cbf1b1b72685dc457695f7acfa766eb6fd02a952f4d",
    "test": "a7e99a29b0e6e537992738055689ea727613c52b7c089b15d506b98312352fee",
}
SOURCES = {
    "sign_lang": (
        "sign.zip",
        "https://www.kaggle.com/api/v1/datasets/download/datamunge/sign-language-mnist",
        "a796b47d268301122f0300cf5fb78aa0",
    ),
    "organamnist": (
        "organamnist.npz",
        "https://zenodo.org/records/10519652/files/organamnist.npz",
        "68e3f8846a6bd62f0c9bf841c0d9eacc",
    ),
    "eurosat": (
        "EuroSAT_RGB.zip",
        "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip",
        "f46e308c4d50d4bf32fedad2d3d62f3b",
    ),
}


def split(y, fraction):
    return train_test_split(
        np.arange(len(y)), test_size=fraction, stratify=y, random_state=42
    )


def load(name, part):
    filename, url, checksum = SOURCES[name]
    path = DATA / name / filename
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != checksum:
            raise ValueError(f"Unexpected archive checksum: {path}")
    if name == "organamnist":
        with np.load(path) as a:
            x, y = a[part + "_images"], a[part + "_labels"].ravel()
        assert len(y) == {"train": 34561, "val": 6491, "test": 17778}[part]
        return x, y
    with ZipFile(path) as z:
        if name == "sign_lang":
            test = part == "test"
            with z.open("sign_mnist_" + ("test" if test else "train") + ".csv") as f:
                a = np.loadtxt(f, delimiter=",", skiprows=1, dtype="u1")
            assert a.shape == (7172 if test else 27455, 785)
            if not test:
                a = a[split(a[:, 0], 0.1)[part == "val"]]
            return a[:, 1:].reshape(-1, 28, 28), a[:, 0]
        files = sorted(
            f
            for f in z.namelist()
            if f.endswith(".jpg") and not f.startswith("__MACOSX")
        )
        classes, y = np.unique([f.split("/")[-2] for f in files], return_inverse=True)
        assert len(files) == 27000 and len(classes) == 10
        train, rest = split(y, 0.30)
        val, test = split(y[rest], 0.5)
        ids = {"train": train, "val": rest[val], "test": rest[test]}[part]
        listing = "\n".join(files[i] for i in ids).encode()
        if hashlib.sha256(listing).hexdigest() != EUROSAT_SPLITS[part]:
            raise ValueError("EuroSAT split differs from frozen file order")
        x = np.stack(
            [
                np.asarray(Image.open(io.BytesIO(z.read(files[i]))).convert("RGB"))
                for i in ids
            ]
        )
        return x, y[ids]
