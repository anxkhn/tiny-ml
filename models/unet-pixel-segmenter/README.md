# Ink segmentation with U-Net

The network separates digit strokes from noisy backgrounds. The 1308 bytes of Python include all learned parameters. Verified result: 92.908404% mean Dice.

![Ink segmentation with U-Net](unet_preview.png)

## Code

[unet_tiny.py](unet_tiny.py), 1308 bytes including the model parameters and inference code.

```python
import numpy as n,base64
def mask(x):
 a=n.unpackbits(n.frombuffer(base64.b85decode('gm9I~v4$S#!S8z8skM%4VJhWrv^iPxEsW~O)-Z%?I8slf8tAgHgx>eDsavBt!Y^aw=*cvqD<wuCt$}-<RcxgBLD763_eM{9qZhsrd!FYyE{q=-MbCs`7rp9yAy~dMW8DhoGP_*YT1=DM2hLG-A5}$<#2Ge15Ue9e!ZMU02u1Ldsb{(FycXBFZ)05dIq-v@2RZVT9QZM>Yu?8)5M$i<#nEe_2f@;m9Vo@{d!E<5t#e$+E$wpN#KrWZ;Wx@MgrxUEFnuid$(V#*_qox0UidySj3W0&PlMp-J`aRl7d{b$Aqc_Gj3Wm=PlMkWMecj!2f`0^Whur}oSxXV)N|(uMevK`DasR#D@wX>uAX;FG<<6K-S3Ox7s3&&U1}{#RbJ@D@O$9rJ@A9$7{Tw0-w4Jogk0x2&U>EtJ@0&97fH@@;Rr@Ci{R)z(R<%&MwP53C%R2^*x1G~gX1Vdw4~=rO0jdNxXO=>A3QpEjAIB!FO-_)(oJg*NJbEo;RnVqt!Zh_GISvK#q+f(Ny<;1Eec^Vra5eTF0|Py=XvIqQYi*=V|l_6d*cW`bEI7-I#7Hd_&zd&oaaI^l#o0aUvng>xXRQic)dnqS-kGp&1px*5PRO|#u9_)Nlub`;`l;Pg=<REkdxzFI=C$3j#nPLFBQg@-F2lLiYVN;+AoYD7rHTn;OIq;bR_6K@PuC1J`jvx*)HS<<28dY3jVoo6k_1Eewv)O2{~>T2lRj'),'u1'))[:4625].reshape(-1,5)@[16,8,4,2,1]
 def f(x,k=3,c=4):
  nonlocal a
  l=c*(len(x)*k*k+1);w=(a[:l].reshape(c,-1)-16)/16;a=a[l:];p=k//2
  z=n.lib.stride_tricks.sliding_window_view(n.pad(x,((0,0),(p,p),(p,p))),(k,k),(1,2))
  return (n.einsum('ahwij,baij->bhw',z,w[:,:-1].reshape(c,-1,k,k))+w[:,-1,None,None]).clip(0)
 def d(x):return f(x.reshape(4,len(x[0])//2,2,-1,2).mean((2,4)))
 def u(x,y):return f(n.r_[x.repeat(2,1).repeat(2,2),y])
 b=f(x[None]);c=d(b)
 return f(u(u(d(c),c),b),1,1)[0]>0
```

## Source data

[MNIST](https://storage.googleapis.com/cvdf-datasets/mnist/) supplies 28 by 28 handwritten digits and integer labels in gzip-compressed IDX files. [data.py](data.py) pads each digit to 32 by 32 and adds uneven lighting, texture and noise. Clean pixels above half intensity define ink.

## Test data and split

Training uses the first 8,000 training digits. The local threshold baseline selects its settings on 500 training examples. There is no separate validation set. The first 1,000 official test digits supply 1,024,000 test pixels. The verifier checks for identical images across the original splits.

## Confusion matrix

Ink is positive. Dice and IoU average scores across images. The matrix pools individual pixels.

Rows show actual classes. Columns show predictions. TN: 922,878. FP: 3,977. FN: 8,840. TP: 88,305. Correct: 1,011,183 of 1,024,000.

| Actual / predicted | Background | Ink |
| --- | --- | --- |
| Background | 922878 | 3977 |
| Ink | 8840 | 88305 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above (positive class: **Ink**, negative class: **Background**).

| Metric | Value | Definition |
| --- | ---: | --- |
| Test samples (N) | 1,024,000 | 1,011,183 correct, 12,817 errors (1.25% error rate) |
| True positives (TP) | 88,305 | Correctly predicted Ink |
| True negatives (TN) | 922,878 | Correctly predicted Background |
| False positives (FP) | 3,977 | Background predicted as Ink (FPR: 0.43%) |
| False negatives (FN) | 8,840 | Ink predicted as Background (FNR: 9.10%) |
| Accuracy | 98.75% | (TP + TN) / N |
| Balanced accuracy | 95.24% | (Sensitivity + Specificity) / 2 |
| Precision (PPV) | 95.69% | TP / (TP + FP) |
| Recall / Sensitivity (TPR) | 90.90% | TP / (TP + FN) |
| Specificity (TNR) | 99.57% | TN / (TN + FP) |
| Negative predictive value (NPV) | 99.05% | TN / (TN + FN) |
| F1 score (Ink) | 93.23% | 2 * Precision * Recall / (Precision + Recall) |
| Macro F1 | 96.27% | Unweighted mean of class F1 scores |
| Matthews correlation (MCC) | 0.9258 | Balanced correlation (-1 to +1) |
| Cohen's kappa | 0.9254 | Agreement above chance |

## How it works

The encoder pools twice to see a wider patch of the page. Two skip connections bring sharp edges back into the decoder. Each of the 925 parameters takes five bits. The separate `ablation.pt` file supplies the comparison model without skips.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy scipy pillow torch
python verify.py
```
