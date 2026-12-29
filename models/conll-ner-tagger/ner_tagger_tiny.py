import numpy as n,zlib,base64
b=base64.b85decode
D=zlib.decompress(b('c-qZb*^<N{2#nR;|NqPTu(MM+L_sjMd73h#TulS!I8G0atq)f=DR3&yeNWLa4Q|E`PIYNBSE{4K-1$h!9B-6EA}><xIKnX1r59!SN{47FR`IB#sS4l=Uk+e~Z`GzD46X3@;}UFOh`F0l^d|ALO;?=oc>5{hNX}o&+QxS@zA+1Lr?DWIPgxor2E!QM?S$dyhtBMym62#+;yw0##A(=O|M0k7M?U&V9Ko9cR5_GeZ)rDa4CqiB#OY+HygS+}oF_XBo0~@z9*8~Qc<B&s*Cx&g$T$`3BTXr9v}wiIm%(SG_2~(@5vjR*&B!`Fe$!Wrukx+XS<DPc=q{DOUY@$sh6IQV=_r^)%^+iyGSIb6)Fx6z<h{;IF#0o(!R)#;KHMm6pM4nf6yJvZ(`y429L=0>9iA>83*Ij;2HaGl5m6j&2hg0r{zI4KI!keIDk-11;1kXf0zsyL>%a6P9lkLU!@G*MREO!yc*9)QLa$lEio0o8VB6Y*#!Zi)QXZ0kn@l*k6$%7IsStG+o?RB#6dZh`c<7y-X|<dkCAU>fwRv1<EMaX?5m$U-MOXH)^g4t7oR;HQEzm$zXC?956M+~7&@Z}`G%x-yO<bmA^RpR}EgKmIgDNW+>oA!w-tq<DGq-oDJ35ofbCO+G^jG9%{}1YI1g!'))
w=n.frombuffer(b('cUFg&nYf3zhFMo+n~H_jWmp%;h-iqJ=UJP0d6|gIhn$<1Z&*m~cxQ}xXs3wV6<CM4h-Zq4-HBP~xvPnX&w5Fjd2@M*tk-s!nuv$EnT2C`q<Oe#nV6S+n1_p)dVHF9$(bvchlZzVXvRy7hFOT2=y{uniB;N#d6|W$h-rF$cA1ulNKEEuiI}K|h<BI8ys>x`j9hYujB`3gv{?'),'B').astype(int)
w=n.stack([w//16,w%16],1).flatten()-8
def f(w):
 c=D[zlib.crc32(w.lower().encode())%len(D)]
 return [w.istitle(),w.isupper(),w[:1].isupper(),w.isalpha(),w.isdigit(),len(w)>3,'-'in w,w.endswith(('an','ish','ese','ian')),w in('in','at','from','to','of'),w in('said','says','told'),not w]+[c==i for i in range(1,6)]
def X(s):
 a=list(map(f,['']+s+['']))
 return [a[i]+a[i+1]+a[i+2]+[1]for i in range(len(s))]
def predict(s):return (n.maximum(0,X(s)@w[:-30].reshape(6,49).T)@w[-30:].reshape(5,6).T).argmax(1).tolist()if s else []
