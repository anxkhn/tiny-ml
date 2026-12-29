from numpy import *
import base64
w=frombuffer(base64.b85decode('M1abGb(#yNVzI)x#K6+V4$Q>R1=Z`=h}`Ml8RH%1|LDc*aPA24jq?Zgboko(IsKLY@BvE%tOgGWeGB#tdk_;7zZHWRXB%rCn<4xpm?(WLz%X+)xjME$!ACDpCR@sBynnoZM1Vwqh?VT5c(47p0>1~vNXq=qJ<}xD!P+9;QQ=nPIp_W9s_a4U#_>S(t@aZ6ar@2vCjf&2;{-?twFxc^wGK=X_!GVso*ASZ(;qY=(<Zqp_%5k4@;K%`<wbK&I9b|fhJL(%4vU0~nTz0yB#eNJ^^A#)Lyk9(T#(n1tCRed&zNAGub}g#My$!Rn7pjU1=4%o)$79f+XuWA{vu~Dj5>ToAWeZ(vs&0+6l8>FRceZCS8m5|?Qqm_hjJNni*w|2D0Faig>?3G'),'<i2')/30000
a,b,c=w.reshape(3,-1)
u=linspace(-1,1,len(a))
v=sin(u*pi/2)
def predict(x,y): return interp(interp(x,v,a)+interp(y,v,b),u,c)
