"""Fit a grayscale field by additive splatting, then refine the byte codes."""
from base64 import b85encode
from pathlib import Path
import numpy as np
import torch as t
from scipy.datasets import ascent

SOURCE = '''from numpy import *
import base64
def render(H,W):
 y,x=ogrid[:H,:W]
 z=124
 for a,b,r,s,h,k in frombuffer(base64.b85decode('%s'),'B').astype(float).reshape(-1,6):
  u=x/W*255-a+1j*(y/H*255-b)
  v=u*exp(.0123j*h)
  z=z+(k-128)*2*exp(-(v.real/1.024**r)**2-(v.imag/1.024**s)**2)
 return z.clip(0,255)
'''


def fit():
    t.set_num_threads(1)
    t.manual_seed(61)
    n = (999-len(SOURCE % ''))*2//15
    photo = ascent().reshape(128,4,128,4).mean((1,3))
    target = t.tensor(photo).float().flatten()-124
    y,x = t.tensor(np.indices(photo.shape).reshape(2,-1)).float()*255/128
    scale = t.tensor([1,1,3,3,1,3.])
    w = t.rand(n,6)*t.tensor([255,255,90,80,255,20])+t.tensor([0,0,90,55,0,118])
    w = (w/scale).requires_grad_()
    opt = t.optim.Adam([w],lr=.55)

    def draw(q,x,y):
        a,b,r,s,h,k = q.T[:,:,None]
        c,d = (.0123*h).cos(),(.0123*h).sin()
        u,v = x-a,y-b
        e = ((c*u-d*v)/1.024**r)**2+((d*u+c*v)/1.024**s)**2
        return (k-128)*2*(-e).exp()

    for step in range(2600):
        if step in (1200,2000,2400):
            opt.param_groups[0]['lr'] *= .36
        idx = t.randint(len(x),(768,))
        q = w*scale
        if step>=2000:
            q = q+(q.round()-q).detach()
        loss = (draw(q,x[idx],y[idx]).sum(0)-target[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with t.no_grad():
            w.clamp_(min=0)
            w.copy_(t.minimum(w,255/scale))
    q = (w.detach()*scale).round()
    residual = target-draw(q,x,y).sum(0)
    moves = t.cat([t.zeros(1,6),t.eye(6),-t.eye(6)])
    for _ in range(14):
        for i in t.randperm(n):
            options = (q[i]+moves).clamp(0,255)
            fields = draw(options,x,y)
            residual += fields[0]
            j = (fields-residual).square().sum(1).argmin()
            q[i] = options[j]
            residual -= fields[j]
    source = SOURCE % b85encode(q.byte().numpy().tobytes()).decode()
    print(n,len(source),10*t.log10(255**2/residual.square().mean()))
    Path(__file__).with_name('gsplat_tiny.py').write_text(source)


if __name__ == '__main__':
    fit()
