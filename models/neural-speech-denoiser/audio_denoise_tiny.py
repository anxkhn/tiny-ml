from numpy import *
import base64
def denoise(wav):
 n=len(wav);w=hanning(128);i=arange(0,n+128,32)[:,None]+arange(128)
 z=fft.rfft(pad(wav,128)[i]*w);a=abs(z)+1e-12;l=log(a/median(a))
 r=lambda d,k:log((roll(a,d,k)+roll(a,-d,k))/a)
 x=stack(broadcast_arrays(l,r(2,0),r(1,1),log(median(a,0)/a),l.mean(1)[:,None],arange(65)/64),-1)
 p=frombuffer(base64.b85decode(b'|Njs70r&*>0s;U3|A+hP`Th3+{rC^`{_g<*0tFB75(5JV4E*{I00aIA0Rj{83Hbv65fA+h`}Yw8`~n92`2'),'b')/8;m=p[:-1].reshape(8,-1)
 g=tanh(x@m[:,:6].T+m[:,6])@m[:,7]+p[-1]
 y=zeros(n+256);add.at(y,i,fft.irfft(z/(1+exp(-g)))*w)
 return y[128:n+128]/1.48828125
