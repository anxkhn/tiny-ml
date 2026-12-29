# Grayscale photo denoiser

Remove Gaussian noise with two passes of the same network. The 928-byte file scored 28.361 dB PSNR, 0.78796 SSIM.

![Grayscale photo denoiser: worked example](./visual.png)

## Code

`dncnn_tiny.py` (928 bytes).

```python
import numpy as n
def f(x):
 w=(n.frombuffer(b'OFJRHJEONIUWQUKLSGM9OJOUTLWSTJER9PG[YLJHJODARINMQ]SMFIOEAPPKSC\\URMIM[LEFPJMQVLTTJ^JJ:KOMQNJ]nUJFX>FW`V4]CWQBESTOIgYGR?MOIFOXRHWXQNENUWO?]PJSOQPCbNRJH`BbKQ?gKJRTQTJUJMNFH=gJ_MQ`MU[O8j9OHaOL][B[NMNMLRDKG\\QLPRROSPH5GL_LOQUNNemODHYMJXJS3[Y\\KeNQOUG;OCNGKG^KOQYHARQJQJJHJNPVMOQSOZIDAKOQXERQRIgYSIMRMZAOPEH\\VXULQPXH<RGNLOTSHOPVP=TNPDq~Bg~Kv 48D}DQ_GO9ZKPCUR@PPWS9SG=GReWHXO9VIOWNNB_=YKVVHC<ZBPORLHgM[M\\RBSL`D%PSdEJXUXTB"GBZIOZKKKYBAQVLIPFKPcbV]P]TV/ZRUd?9=:L`iEDIO^EK:UALGQM:EQY*_U\\@YMDXdYQMO]K\\ZS@VKQCM^LMIKmWP]UDn   4~ }~I5fuCfWcK[6F`TTUJ','B').astype('f')-79)/48
 a,b,c,d,e=n.split(w,[325,338,507,520])
 x=n.asarray(x,'f')
 p=n.lib.stride_tricks.sliding_window_view(n.pad(x,2,'symmetric'),(5,5))
 z=(p.reshape(-1,25)-x.reshape(-1,1))/25
 for m,t in (a,b),(c,d):z=(z@m.reshape(-1,13)+t).clip(0)
 return x+25*(z@e).reshape(x.shape)
def predict(x):return (f(3*f(x))/3).clip(0,255)
```

## Source data

[Berkeley BSDS500](https://github.com/BIDS/BSDS500) supplies the training photographs. The [SelfExSR archive](https://github.com/jbhuang0604/SelfExSR/tree/master/data) supplies the Set5 and Set14 high-resolution PNGs. The verifier converts each image to grayscale on a 0 to 255 scale. There are no class labels. The verifier adds Gaussian noise with standard deviation 25 and seed 42.

## Test data and split

The trainer takes the first 100 JPEGs in the BSDS500 training listing and samples 10,000 patches from the upper-left 320 by 320 pixels of each. It uses all 1,000,000 samples with no validation split. Only the verifier opens the 19 benchmark images: 5 from Set5 and 14 from Set14. The trainer draws fresh noise for each batch.

## Evaluation breakdown

Each cell gives PSNR in dB / SSIM. Higher values indicate a closer match. PSNR uses the full frame. SSIM uses valid 11 by 11 Gaussian windows. Each image counts equally in the means.

Each baseline filter gets its best setting for each image and metric using the clean reference. The search covers Gaussian widths 0.4 to 3.0 in steps of 0.1, odd median widths 3 to 9 and odd Wiener widths 3 to 15. The model uses one fixed setting.

| Image | Noisy | Gaussian | Median | Wiener | DnCNN |
| --- | --- | --- | --- | --- | --- |
| Set5/001 | 20.161/0.26140 | 30.191/0.80502 | 29.038/0.74193 | 28.759/0.74375 | 30.636/0.82273 |
| Set5/002 | 20.192/0.30866 | 29.560/0.82646 | 28.365/0.76656 | 28.355/0.76516 | 30.586/0.85490 |
| Set5/003 | 20.152/0.52281 | 25.316/0.78730 | 24.769/0.77107 | 25.277/0.80122 | 26.721/0.88282 |
| Set5/004 | 20.172/0.25281 | 29.741/0.68870 | 28.633/0.62058 | 28.905/0.65481 | 30.074/0.70296 |
| Set5/005 | 20.171/0.35502 | 27.558/0.80226 | 26.312/0.74314 | 27.049/0.77670 | 29.125/0.85966 |
| Set14/001 | 20.165/0.54520 | 23.950/0.67381 | 21.854/0.52557 | 24.021/0.67822 | 23.864/0.64581 |
| Set14/002 | 20.180/0.40116 | 25.696/0.68624 | 24.008/0.59206 | 25.883/0.73599 | 26.180/0.75829 |
| Set14/003 | 20.173/0.49783 | 25.500/0.71621 | 24.036/0.62149 | 25.002/0.69621 | 25.596/0.70092 |
| Set14/004 | 20.175/0.40764 | 26.575/0.68919 | 25.201/0.59032 | 25.676/0.64595 | 27.178/0.66925 |
| Set14/005 | 20.159/0.58490 | 24.671/0.77483 | 23.354/0.71834 | 24.533/0.77533 | 25.469/0.82899 |
| Set14/006 | 20.163/0.25414 | 29.709/0.68910 | 28.610/0.62189 | 28.870/0.65285 | 30.067/0.70312 |
| Set14/007 | 20.187/0.39349 | 26.744/0.73979 | 25.656/0.65973 | 26.547/0.72243 | 28.042/0.79693 |
| Set14/008 | 20.197/0.27629 | 28.090/0.81303 | 27.103/0.78463 | 28.051/0.77273 | 30.035/0.85355 |
| Set14/009 | 20.155/0.27711 | 28.953/0.75891 | 27.974/0.70858 | 28.209/0.72470 | 30.182/0.79256 |
| Set14/010 | 20.183/0.39123 | 26.288/0.68978 | 25.088/0.60293 | 26.362/0.68935 | 27.245/0.72948 |
| Set14/011 | 20.184/0.28145 | 27.902/0.83055 | 27.085/0.79276 | 28.170/0.79600 | 30.210/0.87211 |
| Set14/012 | 20.163/0.26262 | 28.600/0.77614 | 27.431/0.74218 | 28.375/0.73237 | 30.463/0.79842 |
| Set14/013 | 20.176/0.32294 | 26.009/0.80377 | 25.365/0.77202 | 27.642/0.84036 | 29.794/0.91881 |
| Set14/014 | 20.180/0.46291 | 26.806/0.77927 | 25.856/0.70667 | 25.903/0.72686 | 27.389/0.77995 |
| Set5 | 20.170/0.34014 | 28.473/0.78195 | 27.423/0.72866 | 27.669/0.74833 | 29.428/0.82462 |
| Set14 | 20.174/0.38278 | 26.821/0.74433 | 25.616/0.67423 | 26.660/0.72781 | 27.980/0.77487 |
| Overall | 20.173/0.37156 | 27.256/0.75423 | 26.091/0.68855 | 26.926/0.73321 | 28.361/0.78796 |

## How it works

`f` subtracts 79 and divides by 48 to decode the weights and biases. It pads the edges by reflection, subtracts the center from each 5 by 5 patch and divides by the noise standard deviation. Two layers of 13 units apply a matrix product, a bias and a zero cutoff. The last layer predicts a correction in noise units.

`predict` runs `f` again at triple intensity and divides the result by three. This gives the second pass a smaller effective noise scale while reusing every weight. The last clip keeps pixels in range.

## Reproduce

Run from the repository root with Python 3.11 in an active virtual environment. The verifier downloads missing data into `data/` at the repository root.

```sh
python -m pip install numpy scipy pillow
python models/dncnn-photo-denoiser/verify.py
```
