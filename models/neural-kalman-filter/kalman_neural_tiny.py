import numpy as np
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
  v=.996*v+x*(-0.0297642*1+0.004084751*np.tanh(r/60)+0.00851477*np.tanh(r/220)+0.007566654*np.tanh(r/800)+0.005653302*np.tanh(r/3200))
  x=x+v
  b,c=.996*b,.996**2*c+5.62341e-05
  a,b=a+2*b+c,b+c
 return np.array(out)
