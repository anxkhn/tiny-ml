import numpy as n,base64
def segment(img,click):
 x=n.asarray(img)/255
 z=n.dstack((x,abs(x-x[tuple(click)]),n.linalg.norm(n.indices(x.shape[:2]).T.swapaxes(0,1)-click,axis=2)/28))
 w=n.frombuffer(base64.b85decode('0RsXR85s})0s<i*83_Lb1jE6>2mbm00r~v>0R8#?`v3j`{QeLY8V&#a{~sG32>|~99wHhH|Nr~^{`~s={`(jn6$lLo4B+46|NQ;^6%iE)00R6N8yyJ(_W}F>0r~|C1mfV`{tE~P-`VE;@$fSJ{`dFu0R0sG_WBnY=jcKI0rc+f0qqp&>i-uM0{'),'b')/16
 return n.maximum(z@w[:112].reshape(16,7).T+w[112:128],0)@w[128:-1]+w[-1]>0
