"""Fit a conditional Gaussian-mixture noise predictor with DDPM epsilon MSE.

For a mode m and cumulative alpha a, x_t has mean sqrt(a)*m and
variance v=1-a+a*s^2. Its conditional noise mean is sqrt(1-a) times
the residual divided by v. Average over modes using their posteriors.
"""
from base64 import b85encode
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
import torch as t

from data_split import split

SOURCE = '''import numpy as n,base64
w=n.unpackbits(n.frombuffer(base64.b85decode(b'%s'),'B')).reshape(-1,3)@[4,2,1]
m=n.pad(w.reshape(-1,6),((0,0),(1,1))).reshape(10,5,64)/3.5-1
B=n.linspace(.001,.16,100)
def generate(c,seed=None,trace=False):
 u=m[n.atleast_1d(c)]
 r=n.random.default_rng(seed).standard_normal
 x=r((len(u),64))
 h=[x]
 for b,a in zip(B[::-1],(1-B).cumprod()[::-1]):
  d=x[:,None]-a**.5*u
  v=1-.94*a
  l=-(d*d).sum(2)/(2*v)
  p=n.exp(l-l.max(1,keepdims=True))
  e=((p/p.sum(1,keepdims=True))[:,None]@d)[:,0]*(1-a)**.5/v
  x=(x-b*e/(1-a)**.5)/(1-b)**.5
  if b>B[0]:x+=r(x.shape)*b**.5
  if trace:h.append(x)
 return ((n.array(h) if trace else x)+1).clip(0,2)/2
'''


def train():
    t.set_num_threads(1)
    t.manual_seed(72)
    x, _, y, _ = split()
    x = 2*x.reshape(-1,8,8)[:,:,1:7].reshape(-1,48)-1
    centers = [KMeans(5,n_init=10,random_state=c).fit(x[y==c]).cluster_centers_
               for c in range(10)]
    modes = t.nn.Parameter(t.tensor(np.stack(centers), dtype=t.float32))
    opt = t.optim.Adam([modes], lr=.008)
    x, y = t.tensor(x,dtype=t.float32), t.tensor(y)
    abar = (1-t.linspace(.001,.16,100)).cumprod(0)
    for _ in range(900):
        k = t.randint(len(x),(256,))
        a = abar[t.randint(100,(256,1))]
        noise = t.randn_like(x[k])
        xt = a.sqrt()*x[k]+(1-a).sqrt()*noise
        d = xt[:,None]-a.sqrt()[:,None]*modes[y[k]]
        v = 1-.94*a
        p = (-d.square().sum(2)/(2*v)).softmax(1)
        eps = (p[:,:,None]*d).sum(1)*(1-a).sqrt()/v
        loss = (eps-noise).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    q = ((modes.detach().numpy()+1)*3.5).round().clip(0,7).astype('B')
    bits = (q[...,None] >> np.arange(2,-1,-1)) & 1
    code = b85encode(np.packbits(bits).tobytes()).decode()
    Path(__file__).with_name('ddpm_tiny.py').write_text(SOURCE % code)


if __name__ == '__main__':
    train()
