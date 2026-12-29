# Musical pitch tracker

Estimates a single note even when the fundamental is missing. The **604-byte** model achieved **99.10% exact MIDI accuracy**.

![Musical pitch tracker: worked example](./visual.png)

## Code

[`pitch_tracker_tiny.py`](pitch_tracker_tiny.py) contains 604 bytes including line breaks.

```python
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
```

## Source data

[tones.py](tones.py) synthesizes 3,200-sample waveforms at 8 kHz. Each clip has a MIDI pitch, a missing-fundamental flag and a signal-to-noise ratio. The generator varies vibrato, decay and harmonic strength.

## Test data and split

Training uses 6,000 synthetic clips and no validation clips. Testing uses 1,000 clips. The seed includes the split flag and clip index. Both splits use the same instrument generator. These scores cover isolated synthetic notes.

## Evaluation breakdown

Signed error equals the rounded prediction minus the rounded reference note.

| Semitones | Clips |
| --- | --- |
| -19 | 1 |
| -12 | 3 |
| -7 | 1 |
| -4 | 1 |
| 0 | 991 |
| 12 | 3 |

The groups overlap. Each percentage counts exact notes. The separate half-semitone tolerance test gave the same percentages.

| Group | Clips | Network | Autocorrelation | FFT |
| --- | --- | --- | --- | --- |
| all | 1000 | 99.10% | 68.10% | 54.70% |
| missing | 399 | 99.00% | 69.17% | 0.50% |
| negative SNR | 226 | 97.35% | 61.50% | 57.08% |
| both | 86 | 96.51% | 60.47% | 0.00% |

## How it works

The model tests 145 pitches spaced a quarter semitone apart. It looks for spectral peaks at harmonics and between them. A shared eight-unit network scores each candidate, so the file stores one scorer for the entire pitch range.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model.

```sh
python -m pip install numpy scikit-learn
python verify.py
```

Compare the output with [the recorded run](results.txt).
