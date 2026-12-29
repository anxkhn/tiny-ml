# A photograph stored as a sine network

The network reconstructs the Ascent photograph from coordinates. The 489 bytes of Python include all learned parameters. Verified result: 17.75567851 dB PSNR.

![A photograph stored as a sine network](inr_compare.png)

## Code

[inr_photo_tiny.py](inr_photo_tiny.py), 489 bytes including the model parameters and inference code.

```python
from numpy import *
import base64
def render(H,W):
 y,x,_=ogrid[:H,:W,:1]
 w=frombuffer(base64.b85decode('{1f`~5BT~H@Av=?`0fS>{_*}3==>A!0`vXW5a0X^2>kyL_5TtI7y9}S5&h=}=lu8$>Gk*c>Ko_><_G%~`uhqS`SbAz_4)PE^YIfA_Z1fi>+|pA2?HqoE(i?|{`wmXCj|rl3H|5{8U^|C^a<ws^z82>@$?V*_!#>D`V<lh@&oqf5by&R0}?6j{|O59`V$EM+4J=S+x8^p<NW#L=E4d63HbaVH1_V|?FQHz2nGlF2om-91_}xD2?q!'),'b')/16
 a,b,d=w[:30].reshape(3,10)
 return (124+32*sin(sin((x/W-.5)*8*a+(y/H-.5)*8*b+d)@w[30:180].reshape(10,15))@w[180:]).clip(0,255)
```

## Source data

SciPy downloads [Ascent](https://raw.githubusercontent.com/scipy/dataset-ascent/main/ascent.dat), a 512 by 512 grayscale image stored as a serialized pixel array.

## Test data and split

The trainer fits one image (262,144 pixels), with no validation or held-out images. It compares two candidate decoders on that same photograph. These scores measure reconstruction of the training image.

## Evaluation breakdown

The smaller grids use every fourth or second original pixel. At 2,048 by 2,048 the verifier checks that every fourth sample matches the native rendering. There is no higher-resolution reference.

| Square side (pixels) | PSNR (dB) | SSIM |
| --- | --- | --- |
| 128 | 17.76770116 | 0.36350350 |
| 256 | 17.74850796 | 0.40933859 |
| 512 | 17.75567851 | 0.51724310 |

## How it works

The renderer maps each coordinate through two sine layers of width 10 and 15. A weighted sum produces brightness. It stores 195 signed bytes for the parameters. A larger grid samples the same function more often and adds no new photographic detail.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy scipy pillow pooch
python verify.py
```
