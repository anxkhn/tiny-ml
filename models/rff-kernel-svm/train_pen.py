import base64

import numpy as np
import torch
import torch.nn.functional as F

from common import digits, export

torch.set_num_threads(1)


def fit(x, y, tree, scale=105):
    torch.manual_seed(42)
    m = 416
    rng = np.random.default_rng(42)
    if tree:
        # Z, theta, then three interleaved W/V pairs. Rounding creates zeros.
        p = torch.randn(77, 9, requires_grad=True)
        x = x / 50 - 1
    else:
        phi = torch.tensor(
            np.cos(
                x.numpy() @ rng.normal(size=(16, m)) / scale
                + rng.uniform(0, 2 * np.pi, m)
            ),
            dtype=torch.float,
        )
        p = torch.zeros(m, 10, requires_grad=True)
        mask = F.one_hot(y, 10)
    opt = torch.optim.Adam([p], lr=0.07)
    steps = 1200 if tree else 650
    for i in range(steps):
        t = i / steps
        if tree:
            a = p.clamp(-4, 4)
            q = a + min(1, t * 1.5) * (a.round() - a).detach()
            z = x @ q[:16] / 4
            route = (z @ q[16] * (1 + 20 * t * t)).tanh()[:, None]
            w, v = (z @ q[17:].T).reshape(-1, 3, 2, 10).unbind(2)
            root, left, right = (w * (v / 3).tanh()).unbind(1)
            scores = root + 0.5 * ((1 - route) * left + (1 + route) * right)
            loss = F.cross_entropy(scores, y)
        else:
            a = p.clamp(-1, 1)
            q = a + min(1, t * 1.25) * (a.sign() - a).detach()
            scores = phi @ q / 20
            # Multiclass squared hinge. Binary columns have constant L2 norm.
            margin = scores - scores.gather(1, y[:, None]) + 1 - mask
            loss = margin.relu().square().sum(1).mean()
        opt.zero_grad()
        (loss + 0.001 * p.square().mean()).backward()
        opt.param_groups[0]["lr"] = 0.07 * (1 - t)
        opt.step()
    if tree:
        # Hard inference uses sign(tanh(sigma * dot)) == sign(dot).
        a = q.detach().numpy().astype(int).ravel() + 4
        s = "".join(chr(35 + u + 9 * v) for u, v in np.pad(a, (0, 1)).reshape(-1, 2))
        return f'''import numpy as n
p=n.array([(ord(c)-35)//d%9-4 for c in r"{s}" for d in(1,9)])[:-1].reshape(77,9)
def predict(x):
 z=(x/50-1)@p[:16]/4
 w,v=(p[17:]@z.T).reshape(3,2,10,-1).swapaxes(0,1)
 a,b,c=w*n.tanh(v/3)
 return(a+n.where(z@p[16]>0,c,b)).argmax(0)
'''
    s = base64.b85encode(np.packbits(q.detach().numpy() > 0)).decode()
    return f"""import numpy as n,base64 as b
r=n.random.default_rng(42)
w=r.normal(size=(16,{m}))/{scale}
h=r.uniform(0,2*n.pi,{m})
a=n.unpackbits(n.frombuffer(b.b85decode('{s}'),'B')).reshape(-1,10)*2.-1
def predict(x):return(n.cos(x@w+h)@a).argmax(1)
"""


if __name__ == "__main__":
    x, _, y, _ = digits(True)
    for tree in (False, True):
        src = fit(torch.FloatTensor(x), torch.LongTensor(y), tree)
        export("bonsai" if tree else "rff_svm", src, 600 if tree else 900)
