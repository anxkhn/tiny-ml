"""Quantization-aware fitting with fixed schedules."""
import base64
from pathlib import Path

import numpy as np
import torch as th
from catalogs import pulsar, kepler

HERE = Path(__file__).parent
th.set_num_threads(1)


def fit(x, y, width, activation, positive, steps, scale):
    th.manual_seed(42)
    x, y = th.Tensor(x), th.Tensor(y)
    net = th.nn.Sequential(th.nn.Linear(x.shape[1], width), activation, th.nn.Linear(width, 1))
    opt = th.optim.AdamW(net.parameters(), lr=.035)
    loss = th.nn.BCEWithLogitsLoss(pos_weight=th.tensor(positive))
    for i in range(steps):
        opt.zero_grad()
        a, b, c, d = net.parameters()

        def q(p):
            if i < steps * .7:
                return p
            return p + ((p * scale).round() / scale - p).detach()

        hidden = activation(x @ q(a).T + q(b))
        err = loss((hidden @ q(c).T + q(d)).flatten(), y)
        err.backward()
        opt.step()
        with th.no_grad():
            for p in net.parameters():
                p.clamp_(-4, 4)
    return [(p.detach().numpy() * scale).round().astype(int) for p in net.parameters()]


def radio():
    x, y = pulsar()[:2]
    units = [50, 20, 1, 5, 10, 20, 5, 50]
    a, b, c, d = fit(x / units, y, 5, th.nn.Softsign(), 1.35, 1300, 11)
    s = ''.join(chr(78 + i) for i in np.c_[a, b, c.T].ravel())
    code = f'''def f(x):
 r={d[0]}
 for i in range(0,50,10):
  *w,v=map(ord,{s!r}[i:i+10]);z=sum((a-78)*b/c for a,b,c in zip(w,[*x,1],[50,20,1,5,10,20,5,50,1]));r+=(v-78)*z/(11+abs(z))
 return r
'''
    (HERE / 'pulsar_tiny.py').write_text(code)


def planets():
    x, y = kepler()[:2]
    pre = '''import numpy as n,base64
def g(x):
 a=n.asarray(x).T
 return n.nan_to_num(n.log(n.maximum(abs(n.array([*a,a[11]/a[12],a[13]/a[14],a[8]/a[7],a[6]/a[8],a[1]/a[0]**(1/3)]).T),1e-6)),nan=-3,posinf=10)
'''
    ns = {}
    exec(pre, ns)
    features = ns['g'](x)
    center = features.mean(0).round(1)
    std = features.std(0).round(1)
    a, b, c, d = fit((features-center)/std, y, 10, th.nn.Tanh(), 1.8, 350, 30)
    raw = np.r_[center*10,std*10,np.c_[a,b,c.T].ravel()].round()
    assert abs(raw).max() <= 127
    packed = base64.b85encode(raw.astype('i1').tobytes()).decode()
    code = pre + f'''def f(x):
 p=n.frombuffer(base64.b85decode('{packed}'),'i1')
 m,s=p[:54].reshape(2,-1)/10
 w=p[54:].reshape(10,-1)/30
 return n.tanh((g(x)-m)/s@w[:,:-2].T+w[:,-2])@w[:,-1]+{d[0]}/30
'''
    (HERE / 'exoplanet_tiny.py').write_text(code)


if __name__ == '__main__':
    planets()
