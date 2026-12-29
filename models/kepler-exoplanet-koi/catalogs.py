"""Raw inputs and frozen splits. No preprocessing fitted here."""
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

DATA = Path(__file__).resolve().parents[2] / 'data'
KOI = ('period duration depth impact ror prad model_snr max_sngle_ev max_mult_ev '
       'bin_oedp_sig num_transits dicco_msky dicco_msky_err dikco_msky dikco_msky_err '
       'fwm_stat_sig srho srad steff slogg gmag count').split()


def fetch(name, url, digest):
    path = DATA / name
    if not path.exists():
        raw = urlopen(url, timeout=120).read()
        if url.endswith('.zip'):
            raw = ZipFile(BytesIO(raw)).read(path.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected dataset revision: {path}')
    return path


def pulsar():
    path = fetch('htru2/HTRU_2.csv', 'https://archive.ics.uci.edu/static/public/372/htru2.zip',
                 'b13b4d8929e96ecd196e464c1c8a454c3ac2ffa631015f6388957531a9923f59')
    rows = np.loadtxt(path, delimiter=',')
    _, ix = np.unique(rows[:, :8], axis=0, return_index=True)
    rows = rows[np.sort(ix)]
    x, y = rows[:, :8], rows[:, 8].astype(int)
    a, b = train_test_split(np.arange(len(y)), test_size=.2, random_state=42, stratify=y)
    return x[a], y[a], x[b], y[b]


def kepler():
    path = fetch('koi/cumulative.csv',
                 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+cumulative&format=csv',
                 'a85348f20082d24fb14d4a05a9a44c644b801998fad7cec36f8980eb1f0a69ab')
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r['koi_disposition'] in ('CONFIRMED', 'FALSE POSITIVE')]
    x = np.array([[float(r['koi_' + k] or 'nan') for k in KOI] for r in rows])
    y = np.array([int(r['koi_disposition'] == 'CONFIRMED') for r in rows])
    hosts = np.array([r['kepid'] for r in rows])
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(x, y, hosts))
    assert not set(hosts[a]).intersection(hosts[b])
    assert set(map(bytes, x[a])).isdisjoint(map(bytes, x[b]))
    return x[a], y[a], x[b], y[b]
