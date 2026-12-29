"""Two-hop SGC. Only verify.py requests the held-out ty labels."""

import base64
import hashlib
import pickle
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/planetoid"
DIGESTS = {
    "allx": "508e538e2abdccdd54c4d3e9f49d638b4af7107d85845f66ddea5a5152658b7e",
    "ally": "0c37bbe3b5014ec365e9d393cf4791925e5ed94fb194305d74f064a8d7b50f0e",
    "graph": "5b89f0036ca22909471f1e6558eb42fa06e0c730a577bde5b058b40638f81dc9",
    "test.index": "b101d421688bbaecbd82e8a18f1e282378d6830f3a37666f28ebc47f844341b5",
    "tx": "4eb5f5d0f30f26497eb0ac6ac9719d09c67e284f1ed0385c93f3ef27a671da3d",
    "ty": "ee2e0d4819d9fbcc403689c3bf2e49face401b605932f093bc58ab6461130fdd",
    "x": "fbe9cb5c47200d1b7769a26e579be3b7130b556831f9d850e77c4c74f2599b33",
    "y": "e6c807633307a07ed659249006536a147c7999c797f11a2560752990181b41b3",
}


def read(key):
    path = DATA / ("ind.pubmed." + key)
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/"
            + path.name,
            path,
        )
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGESTS[key]:
        raise ValueError(path)
    if key == "test.index":
        return np.array(raw.split(), dtype=int)
    return pickle.loads(raw, encoding="latin1")


def dataset():
    idx = read("test.index")
    x = np.empty((19717, 500))
    assert np.array_equal(np.sort(idx), np.arange(18717, 19717))
    x[:18717] = read("allx").toarray()
    x[idx] = read("tx").toarray()
    y = read("y").argmax(1)
    assert len(y) == 60 and np.array_equal(x[:60], read("x").toarray())
    val = read("ally")[60:560].argmax(1)
    return x, read("graph"), y, val, idx


def baseline(x, y, power, alpha):
    z = x**power
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    model = MLPClassifier(
        (64,), solver="lbfgs", random_state=42, alpha=alpha, max_iter=500
    )
    return model.fit(z[:60], y).predict(z)


PROP = """ i,j=n.array([(u,v)for u in g for v in set(g[u])|{u}]).T
 d=n.bincount(i)[:,None]**-.5
 for _ in range(2):
  a=x*d;x=n.zeros_like(a);n.add.at(x,i,a[j]);x*=d
 return x"""


def train():
    x, g, y, val, _ = dataset()
    for p in (1, 0.5):
        for alpha in (0.01, 0.1, 1):
            pred = baseline(x, y, p, alpha)
            print("MLP", p, alpha, np.mean(pred[60:560] == val), flush=True)
    scope = {"n": np}
    # Reuse the exact inference expressions. Both templates are local constants.
    exec("def propagate(x,g):\n" + PROP, scope)  # noqa: S102
    best = 0
    for power in (1, 0.75, 0.5, 0.25):
        for center in (False, True):
            prep = f" x=x**{power};x=x/n.linalg.norm(x,axis=1)[:,None]"
            if center:
                prep += ";x-=x.mean(0)"
            exec("def transform(x):\n" + prep + "\n return x", scope)  # noqa: S102
            z = scope["propagate"](scope["transform"](x), g)[:560]
            for norm in (False, True):
                a = z / np.linalg.norm(z, axis=1, keepdims=True) if norm else z
                for c in (1, 100, 10000):
                    model = LogisticRegression(
                        C=c, fit_intercept=False, tol=1e-8, max_iter=500
                    )
                    w = model.fit(a[:60], y).coef_.T
                    diff = w[:, :2] - w[:, 2:]
                    for factor in (1, 1.5, 2, 3):
                        q = np.rint(diff * (7 * factor / abs(diff).max())).clip(-8, 7)
                        pred = (z[60:] @ np.c_[q, np.zeros(500)]).argmax(1)
                        score = np.mean(pred == val)
                        if score > best:
                            best = score
                            blob = base64.b85encode(
                                (q + 8).astype("u1") @ np.array([16, 1], "u1")
                            ).decode()
                            source = f"""import numpy as n,base64
def predict(x,g):
{prep}
 w=n.frombuffer(base64.b85decode('{blob}'),'B')
 x=x@(n.c_[w//16,w%16,w*0+8]-8.)
{PROP}.argmax(1)
"""
                            print(
                                "SGC",
                                power,
                                center,
                                norm,
                                c,
                                factor,
                                best,
                                len(source),
                                flush=True,
                            )
                            (HERE / "gcn_pubmed_tiny.py").write_text(source)


if __name__ == "__main__":
    train()
