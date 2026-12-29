# Spoken digit recognition

Identify a spoken digit from raw audio. The 582-byte file scored 94.67% accuracy.

## Code

`speech_999b.py` (582 bytes). The file ends without a newline.

```python
from numpy import *
def predict(x):a=log(1+abs(fft.rfft(x[(linspace(0,len(x)-108,60,dtype=int)+c_[:108]).T]*hanning(108)))[:,1:].reshape(5,12,18,3).mean(3)).mean(1);return (([*b'K+84($>?#Z" F7OY[)#"88YO->gT@"QZ.XJ-g:-I!&:)G\\<QA 8NX;8=OGW73QO\\<$$WYLE)9$KOQ&PD-\\%(!U UY>73ICZ=!]]C)T"!WC[R(5G_A_9TM_L]]@:1EFDD)96BWA(I<N_\\41EBOX083;WP4?\\/Z % NEB&0$Z632H]=,/!T9$LEA84W.0QN(:VUAgS9 W38D"7:&J(SQ<>OM]:3GL.MQ6@EA5])MU5V236$ZBB7FIS%TDH^!&.9VPF_/1.[3WA0M8M)YK$1(8>#OXU6%).JL_,+V@H9_WKFM]V']//4**c_[:3]%4).reshape(10,-1)@(a-a.mean(1)[:,None]).ravel()+[-8,2,-3,-10,1,6,14,4,1,-2]).argmax()
```

## Source data

The [Free Spoken Digit Dataset](https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/26eb9aaf76e81b692f806f9140c2d2777410d7a1) contains six speakers saying digits 0 through 9. Each input is a mono 8 kHz WAV decoded to signed 16-bit samples.

## Test data and split

For each speaker and digit, recordings 5 through 49 supply 2,700 training clips in total. Recordings 0 through 4 supply 300 test clips. There is no fixed validation set. Optional parameter checks use subsets of the training IDs. The same voices occur on both sides. The separate speaker check retrains on 2,250 clips per fold and tests all 500 clips from the excluded voice.

## Confusion matrix

Rows show the true class. Columns show the prediction. Each entry counts test examples.

The matrix uses the official split. Leaving out one speaker at a time gives 2,072/3,000 (69.07%) across all clips and 218/300 (72.67%) on the official clips alone.

284/300 correct (94.67%).

```text
        0    1    2    3    4    5    6    7    8    9
   0   30    0    0    0    0    0    0    0    0    0
   1    0   28    0    0    2    0    0    0    0    0
   2    0    0   27    2    0    0    0    1    0    0
   3    0    0    0   29    0    0    1    0    0    0
   4    0    0    0    0   30    0    0    0    0    0
   5    0    0    0    0    0   29    0    0    1    0
   6    0    0    0    1    0    1   28    0    0    0
   7    0    0    0    0    0    0    0   30    0    0
   8    0    0    0    1    0    0    4    0   25    0
   9    0    1    0    0    0    0    0    1    0   28
```

## How it works

`linspace` places 60 windows of 108 samples across the clip. A Hann window smooths their edges. The real Fourier transform drops the DC bin, then averages groups of three magnitudes into 18 bands. The code takes logs and averages 12 frames at a time. Subtracting the mean of each block reduces the effect of volume.

Each byte holds three base-four digits. Unpacking gives ten rows of 90 weights for the five time blocks. A dot product plus ten biases picks the winning digit. The trainer can shift all class weights for one feature together without changing the winner, which helps the weights fit four levels.

## Reproduce

Run from the repository root with Python 3.11 in an active virtual environment. The verifier downloads missing data into `data/` at the repository root.

```sh
python -m pip install numpy requests scikit-learn
python models/spoken-digits-fsdd/verify.py
```
