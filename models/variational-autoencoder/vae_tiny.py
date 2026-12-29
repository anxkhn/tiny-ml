import numpy as n,base64
w=n.frombuffer(base64.b85decode(b'1<YY8%7Qv~f+?DUD4LTec!L+Ilm^UlYmmr`l&Pt<iluZ`XH#fLS2&rch`5$nh=!VUd4-jAL}qnIhnjkNT55S`w|K|JW4l&Hig<l9n~W!YofDQwwxc(iXmxn5b*!DWT8qgusEMVuNt<{@&w8bsnbmk_vbfo1hRS(bXU;n|wYZ1aXJ(bUnMqf+e0gN5yM}yur?}W#Y?f)tYgVdybG6@vnW$!(m}Z!FMtFrLo5nYv)oHJ!i<*ndjI>6pb`_eLCY#D-WO$cRB%5|v%!|9Jy~b$FR(Pd5mti@0VMuv|mq@6lYp%9?WK}j~m^O*Fh?-ToyGGlahpdN)yklD3b#*plx)o>aC5gLbn$C8I?`CwoSaoQ5o2Gf2lvt}|S-nDwykm-}nP``YHk_jscZP{)hk18(SY~E+c-*I1iHB!rXm*>IiD!zZXnLr5dWf2uh=-Vkrf8UFcZpc2c6q6ImuYx)SBQCNcWj4tiiu~(Np^^bn1`8pxLJ6(R#&HXR&;iFwug$kmzbD`nRlm$d6<WKc8F$Yh**c0nV5)pxSCj|m}PjUXnUr*tap}tc4SzZX^5(5nV5-)N0n)5rg(U0nTf2+irINsbx2o*Nmqx7nWc(~wv3r}oR?#FhKELYe3zK2%9xj~nPsVmc8aKms)u)|h?rQad3dRLshMZ1XqS3>xS5@Ir<i$khI(dqeP(!?XlBZrc%^B3xOj_bn239rcbRv2mv(!}mxz~mnPr-nM~bJbx~$r&sg|3%r;4|OdYM$InOME2Rcw}JONdv8nu)o|o4K}EtEp$4XQoAJriW>Hw}@$nh>CZdi?(`f)ppHwcb9gGq=|}W$%>4*dAz52n0Se$S$CO-d6$P}WmN'),'B').astype(float)
w=n.stack((w//16,w%16),1).ravel()-8
m=w[:48]/16+.5
a=w[48:336].reshape(48,6)/16
b=w[336:-12].reshape(21,48)/3
i,j=n.triu_indices(6,1)
def encode(x):
 z=(n.asarray(x).reshape(-1,8,8)[:,:,1:7].reshape(-1,48)-m)@a
 return z,z*w[-12:-6]/8+w[-6:]/4-4
def decode(z):
 z=n.asarray(z).reshape(-1,6)
 p=n.c_[z,z[:,i]*z[:,j]]@b
 x=1/(1+n.exp(-p)*(1.03-m)/(m+.03))
 return n.pad(x.reshape(-1,8,6),((0,0),(0,0),(1,1))).reshape(-1,64)
def generate(n):return decode(r(n,6))
r=n.random.randn
