"""Gaussian VAE with a quadratic decoder and straight-through quantization."""
from base64 import b85encode
from pathlib import Path

import torch as t

from data_split import split

SOURCE = '''import numpy as n,base64
w=n.frombuffer(base64.b85decode(b'%s'),'B').astype(float)
w=n.stack((w//16,w%%16),1).ravel()-8
m=w[:48]/16+.5
a=w[48:336].reshape(48,6)/16
b=w[336:-12].reshape(21,48)/3
i,j=n.triu_indices(6,1)
def encode(x):
 z=(n.asarray(x).reshape(-1,8,8)[:,:,1:7].reshape(-1,48)-m)@a
 return z,z*w[-12:-6]/8+w[-6:]/4-4
def decode(z):
 z=n.asarray(z).reshape(-1,6)
 p=n.c_[z,z[:,i]*z[:,j]]@b
 x=1/(1+n.exp(-p)*(1.03-m)/(m+.03))
 return n.pad(x.reshape(-1,8,6),((0,0),(0,0),(1,1))).reshape(-1,64)
def generate(n):return decode(r(n,6))
r=n.random.randn
'''


def train():
    t.set_num_threads(1)
    t.manual_seed(72)
    x = t.tensor(split()[0], dtype=t.float32).reshape(-1,8,8)[:,:,1:7].reshape(-1,48)
    mean = (x.mean(0)*16).round().clamp(0,15)/16
    bias = ((mean+.03)/(1.03-mean)).log()
    i,j = t.triu_indices(6,6,1)
    a = t.nn.Parameter(t.randn(48,6)*.12)
    b = t.nn.Parameter(t.randn(21,48)*.1)
    slope = t.nn.Parameter(t.zeros(6))
    offset = t.nn.Parameter(t.zeros(6))
    opt = t.optim.Adam([a,b,slope,offset], lr=.018)

    def quant(w, scale):
        q = (w*scale).clamp(-8,7).round()/scale
        return w + (q-w).detach()

    for step in range(5000):
        if step in (2500,4200):
            opt.param_groups[0]['lr'] *= .25
        batch = x[t.randint(len(x),(256,))]
        u,v = (a,b) if step < 2500 else (quant(a,16),quant(b,3))
        mu = (batch-mean)@u
        s,o = (slope,offset) if step < 2500 else (quant(slope,8),quant(offset,4))
        logvar = mu*s+o-4
        z = mu + t.randn_like(mu)*(logvar/2).exp()
        features = t.cat([z,z[:,i]*z[:,j]],1)
        recon = (features@v + bias).sigmoid()
        kl = .5*(mu.square()+logvar.exp()-1-logvar).sum(1)
        loss = ((recon-batch).square().sum(1)+.035*kl).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    w = t.cat([mean*16-8,a.flatten()*16,b.flatten()*3,slope*8,offset*4]).detach()
    q = (w.round().clamp(-8,7)+8).byte().numpy()
    code = b85encode((16*q[::2]+q[1::2]).tobytes()).decode()
    Path(__file__).with_name('vae_tiny.py').write_text(SOURCE % code)


if __name__ == '__main__':
    train()
