"""Tied-weight PCA autoencoder with a clipped three-dimensional latent code."""
from base64 import b85encode
import numpy as np
from data import HERE, ecg

SOURCE = '''import numpy as n,base64
w=n.frombuffer(base64.b85decode(b'%s'),'b').reshape(3,140)/%d
def score(x):
 z=n.clip(w@x,%s,%s)
 return ((x-z@w)**2).sum()
def predict(x):return score(x)>%.5f
'''


if __name__ == '__main__':
    x = ecg()
    w = np.linalg.svd(x, full_matrices=False)[2][:3]
    scale = int(127/abs(w).max())
    q = np.rint(w*scale).astype('b')
    w = q/scale
    z = x@w.T
    low, high = np.percentile(z, [10, 90], axis=0).round(2)
    errors = ((x-z.clip(low, high)@w)**2).sum(1)
    threshold = np.percentile(errors, 95)
    code = SOURCE % (b85encode(q.tobytes()).decode(), scale, low.tolist(), high.tolist(), threshold)
    (HERE/'anomaly_ecg_tiny.py').write_bytes(code.encode('ascii'))
