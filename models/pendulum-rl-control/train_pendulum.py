from pathlib import Path
import numpy as np


def score(params):
    # One row per candidate, one column per training seed.
    a,b,c,d,e,f = params.T[:,:,None]
    h = np.array([np.pi, 1])
    t,v = np.array([np.random.default_rng(i).uniform(-h,h) for i in range(200)]).T
    cost = 0
    for _ in range(200):
        x,y,w = np.array([np.cos(t),np.sin(t),v],np.float32).astype(float)
        u = np.where(x>a,-b*y-c*w,(w+d*y)*(e*(1-x)-w*w+f*y*w)*8).clip(-2,2)
        cost += ((t+np.pi)%(2*np.pi)-np.pi)**2+.1*v*v+.001*u*u
        v = (v+.05*(15*np.sin(t)+3*u)).clip(-8,8)
        t = t+.05*v
    return -cost.mean(1)


if __name__ == '__main__':
    rng = np.random.default_rng(42)
    center = [.65,16,4,.4,30,-.75]
    scale = [.15,5,1,.4,2,1]
    best = -np.inf
    for _ in range(15):
        p = rng.normal(center,scale,(64,6)).round(2)
        scores = score(p)
        top = p[scores.argsort()[-10:]]
        center,scale = top.mean(0),top.std(0)+.01
        if scores.max()>best:
            best = scores.max()
            a,b,c,d,e,f = top[-1]
            print(best,top[-1],flush=True)
            src = f'def act(obs):\n x,y,v=map(float,obs)\n return max(-2,min(2,-{b}*y-{c}*v if x>{a} else (v{d:+}*y)*({e}*(1-x)-v*v{f:+}*y*v)*8))\n'
            Path(__file__).with_name('pendulum_tiny.py').write_text(src)
