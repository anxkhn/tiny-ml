import numpy as n,base64
def mask(x):
 a=n.unpackbits(n.frombuffer(base64.b85decode('gm9I~v4$S#!S8z8skM%4VJhWrv^iPxEsW~O)-Z%?I8slf8tAgHgx>eDsavBt!Y^aw=*cvqD<wuCt$}-<RcxgBLD763_eM{9qZhsrd!FYyE{q=-MbCs`7rp9yAy~dMW8DhoGP_*YT1=DM2hLG-A5}$<#2Ge15Ue9e!ZMU02u1Ldsb{(FycXBFZ)05dIq-v@2RZVT9QZM>Yu?8)5M$i<#nEe_2f@;m9Vo@{d!E<5t#e$+E$wpN#KrWZ;Wx@MgrxUEFnuid$(V#*_qox0UidySj3W0&PlMp-J`aRl7d{b$Aqc_Gj3Wm=PlMkWMecj!2f`0^Whur}oSxXV)N|(uMevK`DasR#D@wX>uAX;FG<<6K-S3Ox7s3&&U1}{#RbJ@D@O$9rJ@A9$7{Tw0-w4Jogk0x2&U>EtJ@0&97fH@@;Rr@Ci{R)z(R<%&MwP53C%R2^*x1G~gX1Vdw4~=rO0jdNxXO=>A3QpEjAIB!FO-_)(oJg*NJbEo;RnVqt!Zh_GISvK#q+f(Ny<;1Eec^Vra5eTF0|Py=XvIqQYi*=V|l_6d*cW`bEI7-I#7Hd_&zd&oaaI^l#o0aUvng>xXRQic)dnqS-kGp&1px*5PRO|#u9_)Nlub`;`l;Pg=<REkdxzFI=C$3j#nPLFBQg@-F2lLiYVN;+AoYD7rHTn;OIq;bR_6K@PuC1J`jvx*)HS<<28dY3jVoo6k_1Eewv)O2{~>T2lRj'),'u1'))[:4625].reshape(-1,5)@[16,8,4,2,1]
 def f(x,k=3,c=4):
  nonlocal a
  l=c*(len(x)*k*k+1);w=(a[:l].reshape(c,-1)-16)/16;a=a[l:];p=k//2
  z=n.lib.stride_tricks.sliding_window_view(n.pad(x,((0,0),(p,p),(p,p))),(k,k),(1,2))
  return (n.einsum('ahwij,baij->bhw',z,w[:,:-1].reshape(c,-1,k,k))+w[:,-1,None,None]).clip(0)
 def d(x):return f(x.reshape(4,len(x[0])//2,2,-1,2).mean((2,4)))
 def u(x,y):return f(n.r_[x.repeat(2,1).repeat(2,2),y])
 b=f(x[None]);c=d(b)
 return f(u(u(d(c),c),b),1,1)[0]>0
