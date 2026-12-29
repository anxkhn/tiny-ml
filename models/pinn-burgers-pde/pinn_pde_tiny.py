import numpy as n
def predict(x,t):
 w=n.array([-1000000, 0, 0, -1000000, 0, 0, 1000000])/1e6
 d=n.linspace(-1.6,1.6,129)
 a=(n.asarray(x)[...,None]+d*n.sqrt(t)[...,None])[...,None]*n.pi*[1,2,3]
 p=n.exp(50*(n.cos(a)@w[:3])-25*n.pi*w[6]*d*d)
 return (p*(n.sin(a)@w[3:6])).sum(-1)/p.sum(-1)
