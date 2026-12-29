# A variational autoencoder for digits

Compresses each digit to six numbers. The 1406-byte model scored 95.2778% latent accuracy.

![A variational autoencoder for digits](vae_preview.png)

## Code

[vae_tiny.py](vae_tiny.py), 1406 bytes.

```python
import numpy as n,base64
w=n.frombuffer(base64.b85decode(b'1<YY8%7Qv~f+?DUD4LTec!L+Ilm^UlYmmr`l&Pt<iluZ`XH#fLS2&rch`5$nh=!VUd4-jAL}qnIhnjkNT55S`w|K|JW4l&Hig<l9n~W!YofDQwwxc(iXmxn5b*!DWT8qgusEMVuNt<{@&w8bsnbmk_vbfo1hRS(bXU;n|wYZ1aXJ(bUnMqf+e0gN5yM}yur?}W#Y?f)tYgVdybG6@vnW$!(m}Z!FMtFrLo5nYv)oHJ!i<*ndjI>6pb`_eLCY#D-WO$cRB%5|v%!|9Jy~b$FR(Pd5mti@0VMuv|mq@6lYp%9?WK}j~m^O*Fh?-ToyGGlahpdN)yklD3b#*plx)o>aC5gLbn$C8I?`CwoSaoQ5o2Gf2lvt}|S-nDwykm-}nP``YHk_jscZP{)hk18(SY~E+c-*I1iHB!rXm*>IiD!zZXnLr5dWf2uh=-Vkrf8UFcZpc2c6q6ImuYx)SBQCNcWj4tiiu~(Np^^bn1`8pxLJ6(R#&HXR&;iFwug$kmzbD`nRlm$d6<WKc8F$Yh**c0nV5)pxSCj|m}PjUXnUr*tap}tc4SzZX^5(5nV5-)N0n)5rg(U0nTf2+irINsbx2o*Nmqx7nWc(~wv3r}oR?#FhKELYe3zK2%9xj~nPsVmc8aKms)u)|h?rQad3dRLshMZ1XqS3>xS5@Ir<i$khI(dqeP(!?XlBZrc%^B3xOj_bn239rcbRv2mv(!}mxz~mnPr-nM~bJbx~$r&sg|3%r;4|OdYM$InOME2Rcw}JONdv8nu)o|o4K}EtEp$4XQoAJriW>Hw}@$nh>CZdi?(`f)ppHwcb9gGq=|}W$%>4*dAz52n0Se$S$CO-d6$P}WmN'),'B').astype(float)
w=n.stack((w//16,w%16),1).ravel()-8
m=w[:48]/16+.5
a=w[48:336].reshape(48,6)/16
b=w[336:-12].reshape(21,48)/3
i,j=n.triu_indices(6,1)
def encode(x):
 z=(n.asarray(x).reshape(-1,8,8)[:,:,1:7].reshape(-1,48)-m)@a
 return z,z*w[-12:-6]/8+w[-6:]/4-4
def decode(z):
 z=n.asarray(z).reshape(-1,6)
 p=n.c_[z,z[:,i]*z[:,j]]@b
 x=1/(1+n.exp(-p)*(1.03-m)/(m+.03))
 return n.pad(x.reshape(-1,8,6),((0,0),(0,0),(1,1))).reshape(-1,64)
def generate(n):return decode(r(n,6))
r=n.random.randn
```

## Source data

The [UCI handwritten digits archive](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip) includes 1,797 test images. This experiment uses that subset through `load_digits`. Each row contains 64 pixel counts from 0 to 16 and a digit label.

## Test data and split

[data_split.py](data_split.py) divides pixel values by 16 and stratifies by digit with seed 42. It assigns 1,437 images to training, none to validation and 360 to testing. Writers can appear on both sides. The encoder learns without labels. A support vector classifier (C=10) fits the training means and labels. The PCA baseline also fits the training split only.

## Confusion matrix

Rows show the actual label. Columns show the prediction. The diagonal accounts for 343 of 360 examples.

| Actual | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 35 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 35 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 35 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3 | 0 | 0 | 0 | 36 | 0 | 0 | 0 | 0 | 0 | 1 |
| 4 | 0 | 0 | 0 | 0 | 36 | 0 | 0 | 0 | 0 | 0 |
| 5 | 0 | 0 | 0 | 0 | 0 | 36 | 0 | 0 | 0 | 1 |
| 6 | 0 | 1 | 0 | 0 | 0 | 0 | 35 | 0 | 0 | 0 |
| 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36 | 0 | 0 |
| 8 | 0 | 4 | 0 | 1 | 0 | 1 | 0 | 1 | 28 | 0 |
| 9 | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 3 | 0 | 31 |

| Reconstruction | Mean squared error | PSNR (dB) |
| --- | --- | --- |
| VAE | 0.023558940 | 16.278442 |
| PCA | 0.029939792 | 15.237512 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 360 (343 correct, 17 errors) |
| Accuracy | 95.28% |
| Balanced accuracy (macro recall) | 95.24% |
| Macro precision | 95.58% |
| Macro F1 | 95.21% |
| Weighted F1 | 95.22% |
| Matthews correlation (MCC) | 0.9479 |
| Cohen's kappa | 0.9475 |

<details>
<summary>Per-class breakdown (10 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 36 | 35 | 0 | 1 | 100.00% | 97.22% | 100.00% | 98.59% |
| 1 | 36 | 35 | 5 | 1 | 87.50% | 97.22% | 98.46% | 92.11% |
| 2 | 35 | 35 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 3 | 37 | 36 | 2 | 1 | 94.74% | 97.30% | 99.38% | 96.00% |
| 4 | 36 | 36 | 1 | 0 | 97.30% | 100.00% | 99.69% | 98.63% |
| 5 | 37 | 36 | 3 | 1 | 92.31% | 97.30% | 99.07% | 94.74% |
| 6 | 36 | 35 | 0 | 1 | 100.00% | 97.22% | 100.00% | 98.59% |
| 7 | 36 | 36 | 4 | 0 | 90.00% | 100.00% | 98.77% | 94.74% |
| 8 | 35 | 28 | 0 | 7 | 100.00% | 80.00% | 100.00% | 88.89% |
| 9 | 36 | 31 | 2 | 5 | 93.94% | 86.11% | 99.38% | 89.86% |

</details>

## How it works

The encoder reads the middle six columns of each image. It estimates a mean and log variance for each latent coordinate. Training samples those coordinates and penalizes departures from a standard normal prior. The decoder mixes six coordinates and their 15 pairwise products to reconstruct curved strokes. Two four-bit parameters fit in one byte.

## Reproduce

Run these commands from this folder in a Python 3.11 virtual environment. Leave assertions enabled.

```sh
python -m pip install numpy==2.4.6 scikit-learn==1.9.1 pillow==13.0.0
python verify.py
```

The verifier checks the saved export. [train_vae.py](train_vae.py) contains the training code.
