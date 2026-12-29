import numpy as np
import torch
import torch.nn.functional as F

from common import digits, export

torch.set_num_threads(1)


def graph(x, y, k=15):
    d, j = torch.cdist(x, x).fill_diagonal_(float("inf")).topk(k, largest=False)
    d = d - d[:, :1]
    lo, hi = torch.zeros_like(d[:, :1]), torch.full_like(d[:, :1], 100.0)
    for _ in range(24):
        mid = (lo + hi) / 2
        big = (-d / mid).exp().sum(1, True) > np.log2(k)
        lo, hi = torch.where(big, lo, mid), torch.where(big, mid, hi)
    p = x.new_zeros(len(x), len(x)).scatter_(1, j, (-d / mid).exp())
    p = (p + p.T - p * p.T) * (y[:, None] == y)
    return p.flatten() / p.sum()


def fit(X, Y, seed=42):
    torch.manual_seed(seed)
    x = torch.FloatTensor(X) / 16
    y = torch.LongTensor(Y)
    p = graph(x, y)
    # Two competing hidden units per class. Auxiliary supervision keeps the
    # 2D bottleneck discriminative while optimizing sampled fuzzy graph CE.
    w = torch.randn(64, 20) * 0.25
    c = (
        torch.tensor(
            [
                [0.0, 0.0],
                [1, 2],
                [2, 3],
                [3, 2],
                [0, 2],
                [2, 0],
                [0, 1],
                [3, 3],
                [2, 1],
                [3, 0],
            ]
        ).repeat_interleave(2, 0)
        * 4
    )
    c += torch.randn_like(c) * 0.4
    opt = torch.optim.Adam([w.requires_grad_(), c.requires_grad_()], lr=0.04)
    edges = torch.multinomial(p, 1200 * 1024, replacement=True).reshape(1200, -1)
    for i, e in enumerate(edges):
        t = i / 1200
        alpha = min(1, 1.4 * t)
        a = w.clamp(-1.5, 1.5)
        q = a + alpha * ((a + 0.5).round() - 0.5 - a).detach()
        b = c.clamp(-10, 19)
        r = b + alpha * ((b * 3).round() / 3 - b).detach()
        h = x @ q
        z = (h * 0.85).softmax(1) @ r
        u, v = e // len(x), e % len(x)
        neg = torch.randint(len(x), (len(u), 5))

        def kernel(diff):
            return 1.577 * (diff.square().sum(-1) + 1e-5) ** 0.895

        attraction = kernel(z[u] - z[v]).log1p().mean()
        repulsion = (1 / kernel(z[u, None] - z[neg])).log1p().mean()
        ce = F.cross_entropy(h.reshape(-1, 10, 2).logsumexp(-1), y)
        loss = ce * 4 + min(1, t * 5) * (attraction + 5 * repulsion)
        opt.zero_grad()
        loss.backward()
        opt.param_groups[0]["lr"] = 0.04 * (1 - t)
        opt.step()
    vals = q.detach().numpy().ravel() + 1.5
    code = np.pad(vals, (0, 1)).reshape(-1, 3) @ [1, 4, 16]
    s = "".join(chr(int(v) + 35) for v in code)
    out = "".join(chr(round(v * 3) + 65) for v in r.detach().numpy().ravel())
    # Sharpen the softmax at export. Selected on inner splits 5, 6 and 7.
    return f'''import numpy as n
w=n.array([(ord(c)-35)//d%4-1.5 for c in r"{s}" for d in(1,4,16)])[:-1].reshape(64,20)
b=n.array([ord(c)-65 for c in {out!r}]).reshape(20,2)/3
def project(x):
 h=n.exp(x@w*(1.2/16))
 return h@b/h.sum(1,keepdims=True)
'''


if __name__ == "__main__":
    x, _, y, _ = digits()
    export("parametric_umap", fit(x, y, seed=0))
