from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
import wave
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent


def archive(name, url, digest):
    path = HERE.parents[1] / 'data' / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=120) as response:
            raw = response.read()
        if sha256(raw).hexdigest() != digest:
            raise ValueError('Unexpected download: ' + name)
        path.write_bytes(raw)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Unexpected archive: ' + name)
    return ZipFile(path)


def ecg(test=False):
    with archive('ecg5000/ECG5000.zip',
                 'https://www.timeseriesclassification.com/aeon-toolkit/ECG5000.zip',
                 '41f6de20ac895e9ce31753860995518951f1ed42a405d0e51c909d27e3b3c5a4') as z:
        split = 'TEST' if test else 'TRAIN'
        with z.open(f'ECG5000_{split}.txt') as f:
            if not test:
                # Filter on the label before parsing any waveform.
                x = np.loadtxt(line for line in f if float(line.split(None, 1)[0]) == 1)
                assert x.shape == (292, 141) and (x[:, 0] == 1).all()
                return x[:, 1:]
            x = np.loadtxt(f)
            assert x.shape == (4500, 141) and set(x[:, 0]) == {1, 2, 3, 4, 5}
            return x[:, 1:], x[:, 0] != 1


def speech(test=False):
    rng = np.random.default_rng(20261229 if test else 1729)
    with archive('fsdd.zip', 'https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/'
                 'zip/26eb9aaf76e81b692f806f9140c2d2777410d7a1',
                 '63938a0ef8dee8870149d18fd455ff86e5edb1c7a783b87dd39f23a730cb6d53') as z:
        for name in sorted(z.namelist()):
            if '/recordings/' not in name or not name.endswith('.wav'):
                continue
            if int(Path(name).stem.split('_')[-1]) not in (range(5) if test else range(5, 50)):
                continue
            with wave.open(BytesIO(z.read(name))) as w:
                assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (8000, 1, 2)
                x = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(float)
            white, source = rng.normal(size=(2, len(x)))
            color = np.convolve(source, rng.uniform(.5, .95)**np.arange(64), 'same')
            noise = white + rng.uniform(.4, 1.4)*color/color.std()
            yield x, x + noise*np.linalg.norm(x)/np.linalg.norm(noise)*10**(-5/20)
