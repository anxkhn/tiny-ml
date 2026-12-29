# Twofold image enlargement

Double both image dimensions with one shared subpixel predictor. The 862-byte file scored 31.390 dB PSNR, 0.90618 SSIM.

![Twofold image enlargement: worked example](./visual.png)

## Code

`srcnn_tiny.py` (862 bytes).

```python
import numpy as n
def predict(x):
 w=n.frombuffer(b"PNUYQOWRNOQLNKcWKSFXSYTCWoFOGUJM9OTTQKT[MPMWMOQRQOEPSLQNLLURNPMPTIN~R+<^@\\G.}UkF _ H6UjdQK]P8RQRRNFQPRO\\KNOOWPOKVIKRUSONEiWtSUWX!?~8KJRTQTJUJMN h^b K:}|F'[CTIcOGD=KjQVPLHNDSPKRGBQRBF0aLKR rm[#Ws|~N(VcSDvLu<l\\VMOPMRTRPSNHPLSQSPTOOOPNWTLXPYKTVMdB`KeR98GK^CNDTTM-UNKTVM]MANNOOQFK7iLIe]B^qd!;6AjfgSP@+MP?QLH<=W<NGHK O_.V.OOO3#4 ISC\\M]S`JhY^Np&hPVGOJ2=DGTK QZdZ]G)epJ\\eT9FB@XeHPBP} H]`idbX5:2K]GT=PQ[ECG@aDVWBU\\D",'B').astype('f')-79
 a,b,c=n.split(w,[275,396])
 x=n.asarray(x,'f');h,l=x.shape
 y=n.empty((2*h,2*l),'f')
 p=n.lib.stride_tricks.sliding_window_view(n.pad(x,2,'symmetric'),(5,5))
 for i in range(2):
  for j in range(2):
   z=p[:,:,::1-2*i,::1-2*j].reshape(-1,25)-x.reshape(-1,1)
   for m in a,b:z=(z@m.reshape(-1,11)).clip(0)
   y[i::2,j::2]=x+(z@c).reshape(x.shape)/48**3
 return y.clip(0,255)
```

## Source data

[Berkeley BSDS500](https://github.com/BIDS/BSDS500) supplies the training photographs. The [SelfExSR archive](https://github.com/jbhuang0604/SelfExSR/tree/master/data) supplies the Set5 and Set14 high-resolution PNGs. The verifier converts each image to grayscale on a 0 to 255 scale. There are no class labels. The input is a bicubic reduction to half width and height.

## Test data and split

The trainer takes the first 100 JPEGs in the BSDS500 training listing and samples 10,000 patches from the upper-left 320 by 320 pixels of each. It uses all 1,000,000 samples with no validation split. Only the verifier opens the 19 benchmark images: 5 from Set5 and 14 from Set14.

## Evaluation breakdown

Each cell gives PSNR in dB / SSIM. Higher values indicate a closer match. PSNR uses the full frame. SSIM uses valid 11 by 11 Gaussian windows. Each image counts equally in the means.

Both metrics improve over bicubic interpolation on every image.

| Image | Bicubic | SRCNN |
| --- | --- | --- |
| Set5/001 | 35.812/0.94761 | 36.761/0.95886 |
| Set5/002 | 35.421/0.97019 | 38.018/0.98015 |
| Set5/003 | 26.140/0.90948 | 29.756/0.94869 |
| Set5/004 | 33.601/0.84381 | 34.303/0.86858 |
| Set5/005 | 30.848/0.94457 | 33.056/0.96080 |
| Set14/001 | 23.334/0.68175 | 23.988/0.74891 |
| Set14/002 | 26.617/0.83264 | 27.159/0.86564 |
| Set14/003 | 26.500/0.79284 | 27.462/0.84312 |
| Set14/004 | 27.817/0.77377 | 29.138/0.83574 |
| Set14/005 | 24.736/0.84584 | 26.609/0.90216 |
| Set14/006 | 33.581/0.84364 | 34.284/0.86846 |
| Set14/007 | 29.113/0.89048 | 31.165/0.92261 |
| Set14/008 | 31.296/0.94487 | 32.958/0.95970 |
| Set14/009 | 33.426/0.89692 | 34.829/0.91371 |
| Set14/010 | 27.955/0.83250 | 29.219/0.86960 |
| Set14/011 | 31.660/0.95600 | 34.816/0.96872 |
| Set14/012 | 31.703/0.89071 | 32.784/0.90326 |
| Set14/013 | 25.551/0.94201 | 28.247/0.96642 |
| Set14/014 | 29.383/0.90152 | 31.863/0.93228 |
| Set5 | 32.364/0.92313 | 34.379/0.94342 |
| Set14 | 28.762/0.85896 | 30.323/0.89288 |
| Overall | 29.710/0.87585 | 31.390/0.90618 |

## How it works

The first lines subtract 79 from each weight byte and split the result into three matrices. Symmetric padding supplies a 5 by 5 neighborhood at every pixel. The nested loops flip that neighborhood to predict each corner of the output block with the same weights.

Subtracting the center removes local brightness. Two layers of 11 units keep positive responses. The last product predicts a correction. Dividing by `48**3` reverses the three weight scales. The code adds the center back, interleaves the four corners and clips the result to the image range.

## Reproduce

Run from the repository root with Python 3.11 in an active virtual environment. The verifier downloads missing data into `data/` at the repository root.

```sh
python -m pip install numpy scipy pillow
python models/srcnn-super-resolution/verify.py
```
