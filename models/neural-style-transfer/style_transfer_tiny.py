import numpy as n,base64
def transform(img):
 x=n.asarray(img,dtype=float)/255
 if x.ndim==3:x=x[...,:3]@[.299,.587,.114]
 y,u=n.indices(x.shape)
 h=n.sin(1.6*u+.9*y+n.sin(.16*y))
 z=n.stack(((x-x.mean())/(x.std()+.03),h))
 a=n.lib.stride_tricks.sliding_window_view(n.pad(z,((0,0),(1,1),(1,1)),'edge'),(3,3),axis=(1,2))
 w=n.frombuffer(base64.b85decode('^7ZrP=lT2s1s44S1Njj8`UCj(`}hg`_5c6_8x9gC^${ZM?g04v0{!^-^a>UK|0nPg7v|#i`2Y3)>jCWo1QrDP0{;N@>-hKm008jx1PmAC1rG)c=Jfdj4*LZG`UxKO00<lR><-@Z`uqg@^85D!`Tz?73H<&D0{8R)@&Eb(@%sDm84VE-_6`L0@ci%j1OM#+@A?b__#OKR>hAmt0Ravh5C0=01nBwp2Knm}{Qvg&0R8y={q6_@6an`Q|M?jH8U6zd6AA(U^$Pdi1pW;U5dsVo1@I664d($5_6h_48Ug_b5AOFE_XYv;_5|td0Qn0H^#Awt1_A&55)=IZ3iS;8_6`RD4H5VM9SIRD|N8&`_xafH_4elR&*uH=tOe-o;~NM5^z!fd@%;Ji(-iO+02dDo0{89q<_`z);Qj#v5)A?n_4f1&`WFK4<No&p6!-i56bbb'),'b')/64
 b=n.einsum('cyxij,kcij->yxk',a,w[:288].reshape(16,2,3,3))+w[288:304]
 return n.uint8(255/(1+n.exp(-n.maximum(b,0)@w[304:-3].reshape(3,16).T-w[-3:])))
