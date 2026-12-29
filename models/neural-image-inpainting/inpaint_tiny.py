import numpy as n,base64
def inpaint(img,mask):
 m=n.asarray(mask,bool);x=n.where(m,0,img).astype('f')
 for _ in range(64):
  a=n.pad(x,1,'edge');x[m]=((a[2:,1:-1]+a[:-2,1:-1]+a[1:-1,2:]+a[1:-1,:-2])/4)[m]
 def p(a,k):return n.lib.stride_tricks.sliding_window_view(n.pad(a,k//2,'edge'),(k,k))[m]
 w=n.frombuffer(base64.b85decode('69)1E{}dOo84NI;{|*fXAk_~A{1Wg6{_+m}#P=2V6#w)103`4vLogY^nimTo0ru<o4<R-S3GWjZ3;}`)_sgZs5cSp{4HQ5h8X_?)3kUYJ1d-$O5DXy)^#dFY0rT1I^z;wz#P9p^`w0gC2lvwi{RbWF0NC>mAr#>3?e-5G75FIi@qu2|!Rmq69Q5W23mEOr3IGZs00{>B9OU8)`WgiB0`pZ1(194_9s+^b2M-J8@9Gar;@s!W@zk>M09Enf1OXHC>;5(61FgLGD)P1<Bp@RV2leejC@0#(_0|3n4;JI~5Dg6s0QBwnEU)tS>HWLz=<o0Y_Sh-n?gj}j5ApchF!1L2+vWlG1P$KZf!87t#O}%E'),'b').astype('f').reshape(-1,36)/64
 y=x[m];a=(p(x,5)-y[:,None,None])/16;b=p(m,3)
 for i in range(4):
  z=n.c_[a.reshape(len(y),25),b.reshape(len(y),9)]
  y+=4*((z@w[:,:34].T+w[:,34]).clip(0)@w[:,35]);a=n.rot90(a,1,(1,2));b=n.rot90(b,1,(1,2))
 x[m]=y.clip(0,255);return x
