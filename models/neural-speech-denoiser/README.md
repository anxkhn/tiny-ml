# Neural speech denoiser

Cleans noisy recordings of spoken digits. The **607-byte** model achieved **5.832567 dB SNR gain**.

![Neural speech denoiser: worked example](./visual.png)

## Code

[`audio_denoise_tiny.py`](audio_denoise_tiny.py) contains 607 bytes including line breaks.

```python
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
```

## Source data

[Free Spoken Digit Dataset](https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/26eb9aaf76e81b692f806f9140c2d2777410d7a1) contains mono 8 kHz, 16-bit PCM WAV files. The loader mixes white and colored noise into each clip at 5 dB SNR.

## Test data and split

Training uses 2,700 recordings (indices 5 through 49). Testing uses 300 (indices 0 through 4). There is no validation set. Speakers recur across splits, but recordings differ. Noise seeds are 1729 for training and 20261229 for testing.

## Evaluation breakdown

Each row averages the same 300 noisy clips. SI-SDR measures distortion after allowing a change in overall scale.

| Method | SNR gain (dB) | SI-SDR (dB) |
| --- | --- | --- |
| input | 0.000000 | 4.987702 |
| Wiener | 3.699475 | 8.117119 |
| subtraction | 2.907295 | 7.184629 |
| neural | 5.832567 | 10.551575 |

## How it works

An eight-unit network estimates how much of each frequency bin to keep. It compares the bin with its neighbors and with the typical energy in the recording. The same weights serve every bin. Overlapping windows reconstruct the waveform using the original phase.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model. The loader downloads missing data to `../../data`.

```sh
python -m pip install numpy scikit-learn
python verify.py
```

Compare the output with [the recorded run](results.txt).
