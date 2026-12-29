"""Fit a shared tanh acceleration network by least squares, then tune noise."""
from pathlib import Path
import numpy as np
from tracking import batch, linear, rmse

ROOT = Path(__file__).parent
MODEL = '''import numpy as np
def track(z):
 x=v=b=0.
 a,c=144.,2.25
 out=[]
 for y in z:
  s=a+25
  e=np.nan_to_num(y-x)
  x,v=x+a/s*e,v+b/s*e
  out.append(x)
  k=np.isfinite(y[..., :1])/s
  a,b,c=a-k*a*a,b-k*a*b,c-k*b*b
  r=np.sum(x*x,-1,keepdims=True)
  v=.996*v+x*(%s)
  x=x+v
  b,c=.996*b,.996**2*c+%g
  a,b=a+2*b+c,b+c
 return np.array(out)
'''


def fit():
    truth,_ = batch(range(400))
    v = np.diff(truth,axis=0)
    target = v[1:]-.996*v[:-1]
    x = truth[1:-1]
    r = (x*x).sum(-1,keepdims=True)
    hidden = ['1']+[f'np.tanh(r/{d})' for d in (60,220,800,3200)]
    features = [x]+[x*np.tanh(r/d) for d in (60,220,800,3200)]
    w = np.linalg.lstsq(np.stack(features,-1).reshape(-1,len(hidden)),target.ravel(),rcond=None)[0]
    return '+'.join(f'{a:.7g}*{h}' for a,h in zip(w,hidden)).replace('+-','-')


if __name__ == '__main__':
    net = fit()
    truth,z = batch(range(400,500))
    def neural(q):
        ns = {}
        exec(MODEL%(net,q),ns)
        return rmse(truth,ns['track'](z))
    grid = np.logspace(-5,0,21)
    q = min(grid,key=neural)
    print('neural',q,neural(q))
    (ROOT/'kalman_neural_tiny.py').write_text(MODEL%(net,q))
    for springs in ([0], np.arange(.004,.031,.002)):
        result = min((rmse(truth,linear(z,n,k)),float(n),float(k)) for n in grid for k in springs)
        print('linear RMSE, q, stiffness',result)
