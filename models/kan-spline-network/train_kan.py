"""Feynman I.16.6 in units c=1. Compare three serialized regressors."""
from base64 import b85encode
from pathlib import Path
import numpy as np
import torch as t

HERE = Path(__file__).resolve().parent
HEADER = "from numpy import *\nimport base64\nw=frombuffer(base64.b85decode('%s'),'%s')/%s\n"
KAN = '''a,b,c=w.reshape(3,-1)
u=linspace(-1,1,len(a))
v=sin(u*pi/2)
def predict(x,y): return interp(interp(x,v,a)+interp(y,v,b),u,c)
'''
MLP = '''a,b,c,d=w.reshape(4,-1)
def predict(x,y):return maximum(0,outer(x,a)+outer(y,b)+c)@d
'''
POLY = '''coeffs=w.reshape(13,13)
def predict(x,y): return polynomial.chebyshev.chebval2d(x,y,coeffs)
'''


def data(seed,n):
    x,y = np.random.default_rng(seed).uniform(-1,1,(2,n))
    return x,y,(x+y)/(1+x*y)


def save(name,body,w,scale,dtype='<i2'):
    codes = np.rint(w*scale)
    assert abs(codes).max()<=np.iinfo(dtype).max
    source = HEADER % (b85encode(codes.astype(dtype).tobytes()).decode(),dtype,scale)+body
    print(name,len(source))
    assert len(source)<600
    (HERE/(name+'.py')).write_text(source)


def interp(x,grid,w):
    i = t.searchsorted(grid,x).clamp(1,len(w)-1)
    f = ((x-grid[i-1])/(grid[i]-grid[i-1])).clamp(0,1)
    return w[i-1]+f*(w[i]-w[i-1])


def train():
    t.set_num_threads(1)
    t.manual_seed(20)
    x,y,z = data(20,65536)
    matrix = np.polynomial.chebyshev.chebvander2d(x,y,[12,12])
    coef = np.linalg.lstsq(matrix,z,rcond=None)[0]
    save('poly_baseline',POLY,coef,32767)
    x,y,z = t.tensor(np.stack([x,y,z])).float()
    u = t.linspace(-1,1,52)
    v = (u*t.pi/2).sin()
    w = t.stack([v*.35,v*.35,u]).requires_grad_()
    m = (t.randn(4,87)*.4).requires_grad_()
    opt = t.optim.Adam([{'params':[w],'lr':.003},{'params':[m],'lr':.012}])
    for step in range(6500):
        if step in (3500,5000,6000):
            for group in opt.param_groups:
                group['lr'] *= .3
        idx = t.randint(len(x),(1024,))
        X,Y,Z = x[idx],y[idx],z[idx]
        h = interp(X,v,w[0])+interp(Y,v,w[1])
        pred = interp(h,u,w[2])
        q = m if step<5000 else m+((m*64).round()/64-m).detach()
        a,b,c,d = q
        mlp = (X[:,None]*a+Y[:,None]*b+c).relu()@d
        loss = ((pred-Z)**2+(mlp-Z)**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with t.no_grad():
            m.clamp_(-1.98,1.98)
            w.clamp_(-1.09,1.09)
    save('kan_tiny',KAN,w.detach().numpy(),30000)
    save('mlp_baseline',MLP,m.detach().numpy(),64,'b')


if __name__ == '__main__':
    train()
