"""Fit a cubic-activation residual neural vector field by backpropagating through RK4."""
from pathlib import Path

import torch as th
from oscillator import DT, training


def train():
    th.set_num_threads(1)
    th.manual_seed(13)
    y = th.as_tensor(training()[1])
    w = th.nn.Parameter(th.randn(10, 2, dtype=y.dtype)*.22)

    def field(z):
        return z @ w[:2] + (z @ w[2:6].T)**3 @ w[6:]

    def step(z):
        a = field(z)
        b = field(z+DT*a/2)
        c = field(z+DT*b/2)
        return z + DT/6*(a+2*b+2*c+field(z+DT*c))

    for length in (1, 10, 50):
        # A large line-search trial can diverge on a long cubic rollout.
        opt = th.optim.LBFGS([w], lr=1 if length == 1 else .025,
                             max_iter=100, line_search_fn='strong_wolfe', tolerance_change=1e-12)

        def closure():
            opt.zero_grad()
            z = y[:-1:length]
            loss = 0
            for i in range(1, length+1):
                z = step(z)
                loss = loss + (z-y[i::length]).square().mean()
            loss.backward()
            return loss

        opt.step(closure)
        error = closure().item()/length
        assert error < .01, error
        print(length, error)
    values = (w.detach()*100000).round().int().flatten().tolist()
    Path(__file__).with_name('neural_ode_tiny.py').write_text(f'''import numpy as n
w=n.array({values}).reshape(-1,2)/1e5
def f(z):return z@w[:2]+(z@w[2:6].T)**3@w[6:]
def step(z,h=.1):
 z=n.asarray(z);a=f(z);b=f(z+h*a/2);c=f(z+h*b/2)
 return z+h/6*(a+2*b+2*c+f(z+h*c))
''')


if __name__ == '__main__':
    train()
