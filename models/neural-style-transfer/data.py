from pathlib import Path
import gzip
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data'
SR = DATA / 'sr_bench'


def mnist(split):
    def read(suffix, offset):
        path = DATA / 'mnist' / f'{split}-{suffix}.gz'
        return np.frombuffer(gzip.decompress(path.read_bytes()), 'u1', offset=offset)
    return read('images-idx3-ubyte', 16).reshape(-1, 28, 28), read('labels-idx1-ubyte', 8)
