"""Rank quarter-semitone candidates with one shared harmonic neural scorer."""
import numpy as np
from torch.nn.functional import cross_entropy
from data import HERE
from neural import fit
from tones import tone

FRONT = '''from numpy import *
import base64
def pitch(wav,sr=8000):
 a=abs(fft.rfft(wav*hanning(len(wav)),8192))
 f=440*2**((arange(145)/4-21.5)/12)*8192/sr
 i=f[:,None]*[1,2,3,4,5,6,7,8,.5,1.5,2.5]
 x=log1p(interp(i[:,:,None]*[.994,1,1.006],arange(len(a)),a,right=0).max(2)/(median(a)+1e-12))
'''
BACK = ''' p=frombuffer(base64.b85decode(b'%s'),'b')/%d;m=p[:-1].reshape(8,-1)
 return 47.5+argmax(tanh(x@m[:,:11].T+m[:,11])@m[:,12]+p[-1])/4
def predict_midi(wav,sr=8000):return round(pitch(wav,sr))
'''


if __name__ == '__main__':
    ns = {}
    exec(FRONT+' return x\n', ns)
    x, y = [], []
    for i in range(6000):
        wav, midi, *_ = tone(i)
        x.append(ns['pitch'](wav))
        y.append(round((midi-47.5)*4))
    packed = fit(np.array(x, 'f'), np.array(y), cross_entropy, 1600, 64)
    (HERE/'pitch_tracker_tiny.py').write_bytes((FRONT+BACK % packed).encode('ascii'))
