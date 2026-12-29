import base64
import torch as t
import torch.nn.functional as F
from tasks import ROOT, associations, np


def export(name, params, body):
    w = params.detach().numpy()
    scale = int(np.ceil(abs(w).max() * 1000 / 127)) / 1000
    data = base64.b85encode(np.rint(w / scale).astype("i1").tobytes())
    source = f'import numpy as n,base64\nw=n.frombuffer(base64.b85decode({data!r}),"b")*{scale}\n{body}'
    assert len(source) < 1000
    (ROOT / (name + "_tiny.py")).write_text(source)


def transformer(rng):
    w = t.nn.Parameter(t.randn(7, 8, 8) * 0.35)
    # Start Q and K aligned; optimize them independently.
    with t.no_grad():
        w[3].copy_(w[2])
    opt = t.optim.Adam([w], lr=0.025)
    for step in range(1200):
        k, v, q, y = map(t.from_numpy, associations(rng, 256, rng.integers(2, 6)))
        e, u, Q, K, V, O, H = w
        logits = ((e[k] @ K) * (e[q] @ Q)[:, None]).sum(-1) / 8**0.5
        out = (logits.softmax(1)[:, :, None] * (u[v] @ V)).sum(1) @ O @ H
        opt.zero_grad()
        loss = F.cross_entropy(out, y)
        loss.backward()
        opt.step()
    print("attention train loss", loss.item())
    export(
        "transformer_kv",
        w,
        """e,u,Q,K,V,O,H=w.reshape(7,8,8)
def f(x):
 k,v=n.array(x[:-1]).reshape(-1,2).T
 s=e[x[-1]]@Q@(e[k]@K).T/8**.5
 a=n.exp(s-s.max())
 return (a/a.sum()@(u[v]@V)@O@H).argmax()
""",
    )


if __name__ == "__main__":
    t.set_num_threads(1)
    t.manual_seed(33)
    transformer(np.random.default_rng(11))
