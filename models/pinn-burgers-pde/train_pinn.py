"""Burgers PINN with a Cole-Hopf-inspired softmax hidden layer."""
from pathlib import Path

import torch as th


def train():
    th.set_num_threads(1)
    th.set_default_dtype(th.float64)
    th.manual_seed(42)
    # Both projections are learned independently. The Gaussian attention
    # prior spreads like the heat kernel; its bandwidth is learned too.
    w = th.nn.Parameter(th.tensor([-.65, .02, -.01, -.72, .01, .02, .9]))
    d = th.linspace(-1.6, 1.6, 129)
    k = th.arange(1, 4)
    nu = .01 / th.pi

    def net(x, t):
        angles = (x + d * t.sqrt()).unsqueeze(-1) * th.pi * k
        logits = 50 * (angles.cos() @ w[:3]) - w[6] * d.square() / (4 * nu)
        return (logits.softmax(1) * (angles.sin() @ w[3:6])).sum(1, keepdim=True)

    x = th.cat((th.rand(256, 1), .025 * th.rand(128, 1))).requires_grad_()
    t = th.rand_like(x).requires_grad_()
    b = th.linspace(-1, 1, 97)[:, None]
    opt = th.optim.LBFGS([w], max_iter=120, line_search_fn='strong_wolfe',
                        tolerance_change=1e-15, tolerance_grad=1e-11)

    def closure():
        opt.zero_grad()
        u = net(x, t)
        ux, ut = th.autograd.grad(u.sum(), (x, t), create_graph=True)
        uxx, = th.autograd.grad(ux.sum(), x, create_graph=True)
        pde = ut + u * ux - nu * uxx
        initial = net(b, b * 0) + th.sin(th.pi * b)
        boundary = net(b.sign(), b.abs())
        loss = pde.square().mean() + 10 * initial.square().mean() + boundary.square().mean()
        loss.backward(inputs=[w])
        return loss

    initial = opt.step(closure).item()
    final = closure().item()
    print('initial loss', initial, 'final loss', final, w)
    assert final < 1e-9
    weights = (1e6 * w.detach()).round().int().tolist()
    Path(__file__).with_name('pinn_pde_tiny.py').write_text(f'''import numpy as n
def predict(x,t):
 w=n.array({weights})/1e6
 d=n.linspace(-1.6,1.6,129)
 a=(n.asarray(x)[...,None]+d*n.sqrt(t)[...,None])[...,None]*n.pi*[1,2,3]
 p=n.exp(50*(n.cos(a)@w[:3])-25*n.pi*w[6]*d*d)
 return (p*(n.sin(a)@w[3:6])).sum(-1)/p.sum(-1)
''')


if __name__ == '__main__':
    train()
