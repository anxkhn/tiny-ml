from numpy import *
import base64
def pitch(wav,sr=8000):
 a=abs(fft.rfft(wav*hanning(len(wav)),8192))
 f=440*2**((arange(145)/4-21.5)/12)*8192/sr
 i=f[:,None]*[1,2,3,4,5,6,7,8,.5,1.5,2.5]
 x=log1p(interp(i[:,:,None]*[.994,1,1.006],arange(len(a)),a,right=0).max(2)/(median(a)+1e-12))
 p=frombuffer(base64.b85decode(b'0R#jC{`~#`|NQ*%5B&B1{Qm<00sjXK3G@d25dZ}L|Ni~}{qYhA4gmxI{{;X0{QB|_3;+E700aL6|NZ{$69518{s0030r><35%mB3{{j5||NjB}{21y00|Ed50s#R3008STga'),'b')/7;m=p[:-1].reshape(8,-1)
 return 47.5+argmax(tanh(x@m[:,:11].T+m[:,11])@m[:,12]+p[-1])/4
def predict_midi(wav,sr=8000):return round(pitch(wav,sr))
