import numpy as n,base64
w=n.frombuffer(base64.b85decode(b'78Vr~IsgCw002NfKR!Jwg@c5G'),"b")*0.037
X=n.c_[n.tile(n.eye(4),(2,1)),n.arange(8)//4]
def f(s):
 h=0
 for x in X[list(s)]:
  d=n.logaddexp(0,x@w[:5]+w[5])
  h=n.exp(-d*n.exp(w[16:]))*h+d*(x@w[6:11])*x[:4]
 return ((x@w[11:16])*h).argmax()
