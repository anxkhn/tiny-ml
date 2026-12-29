"""Tic-tac-toe. Board signs are relative to the player about to move."""
from base64 import b85encode
from pathlib import Path
from time import monotonic
import numpy as np
import torch as t

SOURCE = '''from numpy import *
import base64
w=frombuffer(base64.b85decode('%s'),'b')/64
def net(b):
 x=array(b)
 z=maximum(0,r_[x==1,x==-1,1]@w[:456].reshape(19,24))@w[456:].reshape(24,10)
 return exp(z[:9]),tanh(z[9])
def end(b):
 return anywin(b) or 0 not in b
def anywin(b):
 return -3 in [b[i]+b[i+j]+b[i+2*j] for i,j in ((0,1),(3,1),(6,1),(0,3),(1,3),(2,3),(0,4),(2,2))]
def play(b,i):return tuple(-x-int(j==i) for j,x in enumerate(b))
def search(b,n=24,f=net):
 d={}
 def go(b):
  if anywin(b):return -1
  if 0 not in b:return 0
  if b not in d:
   p,v=f(b)
   p=p*(array(b)==0)
   d[b]=p/p.sum(),zeros(9),zeros(9)
   return v
  p,c,s=d[b]
  i=where(p,s/maximum(1,c)+2*p*sqrt(1+c.sum())/(1+c),-inf).argmax()
  v=-go(play(b,i))
  c[i]+=1
  s[i]+=v
  return v
 for _ in range(n+1):go(b)
 return d[b][1]
'''


def export(a,b):
    w = t.cat([a.flatten(),b.flatten()]).detach().numpy()
    return SOURCE % b85encode(np.rint(w*64).clip(-128,127).astype('i1').tobytes()).decode()


def train():
    start = monotonic()
    t.set_num_threads(1)
    t.manual_seed(81)
    rng = np.random.default_rng(81)
    a,b = [(t.randn(*shape)*.2).requires_grad_() for shape in [(19,24),(24,10)]]
    opt = t.optim.Adam([a,b],lr=.012)
    grid = np.arange(9).reshape(3,3)
    sym = np.stack([np.rot90(g,i).flatten() for g in (grid,grid.T) for i in range(4)])
    replay = []
    for epoch in range(40):
        ns = {}
        exec(export(a,b),ns)
        cache = {}

        def noisy(state):
            if state not in cache:
                cache[state] = ns['net'](state)
            p,v = cache[state]
            if state == board:
                p = .75*p + .25*rng.dirichlet(np.ones(9)*.5)*p.sum()
            return p,v

        for game in range(60):
            board = (0,)*9
            history = []
            while not ns['end'](board):
                pi = ns['search'](board,36,noisy)/36
                history.append((board,pi))
                move = rng.choice(9,p=pi) if len(history)<6 else pi.argmax()
                board = ns['play'](board,move)
            result = int(ns['anywin'](board))
            for state,pi in reversed(history):
                replay.append((state,pi,result))
                result = -result
        replay = replay[-3500:]
        states,policies,values = map(np.asarray,zip(*replay))
        x = t.tensor(states[:,sym].reshape(-1,9))
        x = t.cat([x==1,x==-1,t.ones(len(x),1)],1)
        p = t.tensor(policies[:,sym].reshape(-1,9)).float()
        v = t.tensor(values.repeat(8)).float()
        for _ in range(160):
            i = t.randint(len(x),(256,))
            z = (x[i]@a).relu()@b
            loss = ((z[:,9].tanh()-v[i])**2-(p[i]*z[:,:9].log_softmax(1)).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with t.no_grad():
                a.clamp_(-2,1.98)
                b.clamp_(-2,1.98)
    source = export(a,b)
    print(len(source),monotonic()-start)
    Path(__file__).with_name('alphazero_tiny.py').write_text(source)


if __name__ == '__main__':
    train()
