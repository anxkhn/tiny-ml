import base64
import torch as t
import torch.nn.functional as F
from tasks import ROOT, streams, np


def export(name, params, body):
    w = params.detach().numpy()
    scale = int(np.ceil(abs(w).max() * 1000 / 127)) / 1000
    data = base64.b85encode(np.rint(w / scale).astype("i1").tobytes())
    source = f'import numpy as n,base64\nw=n.frombuffer(base64.b85decode({data!r}),"b")*{scale}\n{body}'
    assert len(source) < 1000
    (ROOT / (name + "_tiny.py")).write_text(source)


def ssm(rng):
    # Five input channels: four payload indicators and the marker.
    w = t.nn.Parameter(t.tensor([0.0] * 5 + [-1.0] + [0.25] * 10 + [-2.0] * 4))
    opt = t.optim.Adam([w], lr=0.045)
    # LTI: all five channels enter each of four outputs through a
    # learned 5x4 matrix. Fit several fixed decays on identical streams.
    decay = t.tensor([0.5, 0.9, 0.97, 0.99, 1.0])
    linear = t.nn.Parameter(t.zeros(len(decay), 5, 4))
    base = t.optim.Adam([linear], lr=0.02)
    for step in range(1100):
        length = rng.integers(16, 33)
        tokens, y = map(t.from_numpy, streams(rng, 128, length))
        x = t.cat((F.one_hot(tokens % 4, 4), (tokens // 4).unsqueeze(-1)), 2).float()
        d = F.softplus(x @ w[:5] + w[5])
        B, C = x @ w[6:11], x @ w[11:16]
        # Unroll analytically: each write decays over all later steps.
        later = d.flip(1).cumsum(1).flip(1) - d
        h = (
            (d * B)[:, :, None] * x[:, :, :4] * t.exp(-later[:, :, None] * w[16:].exp())
        ).sum(1)
        # Penalize background writes and decay to favor persistent memory.
        loss = (
            F.cross_entropy(h * C[:, -1:], y)
            + 0.1 * w[6:10].square().sum()
            + 0.01 * w[16:].exp().sum()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        kernel = decay[:, None] ** t.arange(length - 1, -1, -1)
        out = t.einsum("dl,blc->dbc", kernel, x) @ linear
        err = F.cross_entropy(out.flatten(0, 1), y.repeat(len(decay)))
        base.zero_grad()
        err.backward()
        base.step()
    print("selective train loss", loss.item())
    export(
        "mamba_ssm",
        w,
        """X=n.c_[n.tile(n.eye(4),(2,1)),n.arange(8)//4]
def f(s):
 h=0
 for x in X[list(s)]:
  d=n.logaddexp(0,x@w[:5]+w[5])
  h=n.exp(-d*n.exp(w[16:]))*h+d*(x@w[6:11])*x[:4]
 return ((x@w[11:16])*h).argmax()
""",
    )
    # Select a single decay on fresh training-length streams.
    tokens, y = streams(rng, 4096, 24)
    weights = linear.detach().numpy()
    acc = [np.mean(lti(tokens, a, m) == y) for a, m in zip(decay.numpy(), weights)]
    i = np.argmax(acc)
    np.savetxt(ROOT / "lti.txt", np.r_[decay[i].item(), weights[i].ravel()], fmt="%.9g")


def lti(tokens, decay, weights):
    kernel = decay ** np.arange(tokens.shape[1] - 1, -1, -1)
    x = np.concatenate((np.eye(4)[tokens % 4], (tokens // 4)[..., None]), axis=2)
    return (kernel @ x @ weights).argmax(1)


if __name__ == "__main__":
    t.set_num_threads(1)
    t.manual_seed(33)
    t.randn(7, 8, 8)  # Preserve the original initialization sequence.
    ssm(np.random.default_rng(12))
