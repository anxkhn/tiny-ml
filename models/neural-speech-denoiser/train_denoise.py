"""Fit a phase-sensitive mask by minimizing complex spectral MSE."""
import numpy as np
from data import HERE, speech
from neural import fit

FRONT = '''from numpy import *
import base64
def denoise(wav):
 n=len(wav);w=hanning(128);i=arange(0,n+128,32)[:,None]+arange(128)
 z=fft.rfft(pad(wav,128)[i]*w);a=abs(z)+1e-12;l=log(a/median(a))
 r=lambda d,k:log((roll(a,d,k)+roll(a,-d,k))/a)
 x=stack(broadcast_arrays(l,r(2,0),r(1,1),log(median(a,0)/a),l.mean(1)[:,None],arange(65)/64),-1)
'''
BACK = ''' p=frombuffer(base64.b85decode(b'%s'),'b')/%d;m=p[:-1].reshape(8,-1)
 g=tanh(x@m[:,:6].T+m[:,6])@m[:,7]+p[-1]
 y=zeros(n+256);add.at(y,i,fft.irfft(z/(1+exp(-g)))*w)
 return y[128:n+128]/1.48828125
'''


def loss(logits, target):
    return ((logits.sigmoid()*target[:, 0]-target[:, 1])**2).mean()


if __name__ == '__main__':
    ns = {}
    exec(FRONT+' return x,z\n', ns)
    features = ns['denoise']
    rng = np.random.default_rng(93)
    rows = []
    for clean, noisy in speech():
        x, z = features(noisy)
        _, s = features(clean)
        # Project the target onto the mixture phase; balance utterance levels.
        a = abs(z)+1e-12
        y = np.stack((a, (s*z.conj()).real/a), -1)/np.sqrt(np.mean(a*a))
        idx = rng.integers(a.size, size=512)
        rows.append(np.c_[x.reshape(-1, 6)[idx], y.reshape(-1, 2)[idx]])
    assert len(rows) == 2700
    data = np.vstack(rows).astype('f')
    packed = fit(data[:, :6], data[:, 6:], loss, 4000, 2048)
    (HERE/'audio_denoise_tiny.py').write_bytes((FRONT+BACK % packed).encode('ascii'))
