"""Grid search on training starts only. Run from this directory."""
from pathlib import Path
import numpy as np
from control import landing, returns

ROOT = Path(__file__).parent
CART = '''def act(s):
 x,v,a,w=s
 return int(x+%d*v+%d*a+%d*w>0)
'''
CAR = '''def act(s):
 return %g if s[1]>0 else -%g
'''
# Minimum squared thrust for the remaining discrete double-integrator steps.
# Target velocity (0,-.3) at the pad. Limit thrust to 22 m/s^2.
ROCKET = '''def act(s):
 x,y,u,v,i=s
 n=max(1,%d-i)
 k=-600/(n*(n+1))
 d=-10*(4*n+1)/(n*(n+1))
 a=k*x+d*u if n>1 else -10*u
 b=max(0,9.81+(k*(y-.03*n)+d*(v+.3) if n>1 else -10*(v+.3)))
 r=max(1,(a*a+b*b)**.5/22)
 return a/r,b/r
'''


def search(filename, candidates, score):
    best = -np.inf
    for src in candidates:
        ns = {}
        exec(src,ns)
        reward = score(ns['act'])
        if reward > best:
            best = reward
            (ROOT/filename).write_text(src)
            print(filename, best, src)


if __name__ == '__main__':
    search('cartpole_tiny.py', (CART%(v,a,w) for v in (1,2) for a in (6,12,18) for w in (2,4)),
           lambda f: returns('CartPole-v1',f,range(32)).mean())
    search('mountaincar_tiny.py', (CAR%(f,f) for f in (.08,.1,.12,.15,.2,.25,.3,.4,.5)),
           lambda f: returns('MountainCarContinuous-v0',f,range(64)).mean())
    def score(f):
        x,speed,time = np.array([landing(f,i) for i in range(128)]).T
        return -np.mean(100*((x>.1)|(speed>.5))+x+speed+.01*time)
    search('rocket_tiny.py',(ROCKET%n for n in range(60,121,5)),score)
