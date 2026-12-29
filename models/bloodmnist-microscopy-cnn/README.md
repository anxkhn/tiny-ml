# Blood cell microscopy

The CNN classifies blood cells from small color images. The 2354 bytes of Python include all learned parameters. Verified result: 91.6106% accuracy.

![Blood cell microscopy: worked example](./visual.png)

## Code

[bloodmnist_tiny.py](bloodmnist_tiny.py), 2354 bytes including the model parameters and inference code.

```python
import numpy as n,base64
def predict(x):
 b=base64.b85decode('tu&G~88k^YjWIQ;&ortye7sq``zp7!r!s%C@HmFK!7zU_&@Ndr^)T5lA~dHj6fs0F%00KadbhhU$iOc+?6wFtv^v#1vo0epEiIugA2IbXWG`PaBQba}JuKxfv@f(UdcKi8a<^PNFEB^9F15kA@4f*!hCjEzjz2=SeJT$uG%imq>nyY^4J(Z;e=ZU&l`14G7dtFE^1JG}M8ju3n7wGkT{(a}(zmv~Q9wmNTR|m1V?nMz*FIl9%|MAnQ^l=A`zudD0m28xW@~g(=#!|)Q`@ytZ9)P8#@lVV8f`ZlZZ_p|Hto&Eq_w!yZ6xEG>Rp!Wb(ZB3IZyxlU0jXXBW$YUjmX>oe>1i@D~ZJ;P0FREho<gJB$7!j(n#ZSM`n^F>4lqWs>vj>wNz=jBNM-5l38r5%I>xo-?DFa^2=<tSuK)FEtc7H^+_$3Nh4Q3?VYyNMG#qbXlAja8*N0`P`PE2No1|bCAV#~ZIv67Ia964ER{;!ay0UBU1qb_B$8Pb;bQh@SM1QjG-M=GNw*t~r5&-`CUVIwk~r&itsaV@Vh5+S<uJ-^IOTF{rFGV$amggMI~#G!X;r%}vfFLHXq{JGWU>}hNhafMsU&VW5=^^tZ6ryV%VgjCZQE;Zl1n3QTeY@UnoYK%Y{b)wwvlm9eX`qi)=jr1yKSA>F0$6ia49R5w(L$tRK0lgDpsRmsavi|9E!$uk<9Ck_g!r-zm2P8vbiOl*yL`++m^)Jk~C74zyFT8ES6gwzG)hk$z*O<Byr1pPIjAhxg>UZq>;&-lFik<+cdIAEv%V#_7uuhS)AIo+mhRDK!%x(sU(rhu5HO}&+BEH=^WUtBg-kR_LnV5xovGUl5Hm(O-Uqn(ou0KCDzTXXF_A0=9+CeZMMfGu11_rS$&o^(@m)wZpu<krlXCv<&xVhQOewLMwCg(Y>_tQjjwzc-U%@R98$*@dWYwA%~X2ZZMR=;a+Y0Xi)FUkthQ}kmu>S&$sH*ulxis=h_dT(Nu-uh1gt@&jpu8Qs_fHiHM?J(vRLeL+ia2+*9_RJX}2ntOElI?Jg&PeNjlqRDB*|QX7?!^YB?*GTV95FbZ9oLmf3Bxw(PshQ$-Yux+t7RJ6`ftB}t_H@LhC{IUF#|)Lz>rm)~XgrlyX$Y}CfvaklHQ%`LXuZTDSu&M9P%U9SJzZM$6TGfJzvDD1Jy;f7dXO*WHyXr-1$i%M5pb=fVJTXfnuN;0`%Aha5`*)46y8g5G@Zd)y~*<IFKrLt*ccS#v-HdAT1n`yS%ZAB|gmmRWi_1QM#nnwQie|)cN{;o9Rvb$riU3J@i^uKjovPT=O*&UA3)Q&jZy6tX+w3<#fl8Q*=a?O34@1>3DoO9P+xvOqXxYJRl+>NA?MD1<2YpvPXqLsLvm)TivSmU}~Wo^kVyGvY>>vh`T#Oy<6ih2I_U$d3DCc9szva4gQ$7HdVQ)Qw;sG$={w;OIW-@3PBElkTUM<QxjBXLI>am%IJTPAKvuCwQ~uIOxyXuYnxtJf?-t4QT>w&ap$@2=TgS4SL?xZL+wEX0=5YMg?`+U&N+UA9+UiTk$ld3|*!98pabQoX8@NnF;)E0<kmR_&feRi?e`rM7t_)-;@+IHjn#`&8Q}l3Lwfw@r1YB<@A?w7A)={W@}3{IYE&')
 a=n.frombuffer(b,'<e',104).astype('f');w=n.unpackbits(n.frombuffer(b,'B',offset=208)).reshape(-1,3)@[4,2,1]-4
 def f(x):
  i=j=0
  for c,k,p in[(8,1,1),(10,3,2),(14,2,2),(12,3,1),(8,1,1)]:
   l=j+c*x.shape[1]*k*k
   x=n.lib.stride_tricks.sliding_window_view(x,(k,k),(2,3))
   x=n.einsum('bihwkl,oikl->bohw',x,w[j:l].reshape(c,-1,k,k).astype('f'),optimize=True)*a[i:i+c,None,None]+a[i+c:i+c*2,None,None]
   i+=2*c;j=l
   if p==2:x=x.reshape(len(x),c,len(x[0,0])//2,2,-1,2).max((3,5))
   if j<len(w):x=x.clip(0)
  return x.mean((2,3))
 x=(x.astype('f').transpose(0,3,1,2)-160)/64
 return sum(f(n.rot90(y,r,(2,3)))for y in(x,x[:,:,::-1])for r in range(4)).argmax(1)
```

## Source data

[BloodMNIST](https://zenodo.org/records/10519652/files/bloodmnist.npz) comes from the MedMNIST collection. The NPZ archive pairs 28 by 28 RGB microscope images with integer cell labels.

## Test data and split

The official split has 11,959 training, 1,712 validation and 3,421 test images. Training selects a quantized checkpoint on validation accuracy. The verifier checks its hash before scoring the test set.

## Confusion matrix

Labels follow MedMNIST order: 0 basophil, 1 eosinophil, 2 erythroblast, 3 immature granulocyte, 4 lymphocyte, 5 monocyte, 6 neutrophil, 7 platelet.

Rows show actual classes. Columns show predictions. Correct: 3,134 of 3,421.

| Actual / predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 235 | 0 | 0 | 4 | 1 | 3 | 1 | 0 |
| 1 | 8 | 605 | 0 | 4 | 0 | 0 | 7 | 0 |
| 2 | 11 | 0 | 276 | 14 | 1 | 0 | 7 | 2 |
| 3 | 47 | 5 | 0 | 491 | 4 | 8 | 24 | 0 |
| 4 | 9 | 1 | 0 | 10 | 223 | 0 | 0 | 0 |
| 5 | 16 | 0 | 1 | 75 | 9 | 183 | 0 | 0 |
| 6 | 1 | 1 | 0 | 9 | 1 | 0 | 654 | 0 |
| 7 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 467 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 3,421 (3,134 correct, 287 errors) |
| Accuracy | 91.61% |
| Balanced accuracy (macro recall) | 90.07% |
| Macro precision | 91.47% |
| Macro F1 | 90.15% |
| Weighted F1 | 91.56% |
| Matthews correlation (MCC) | 0.9027 |
| Cohen's kappa | 0.9019 |

<details>
<summary>Per-class breakdown (8 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 244 | 235 | 92 | 9 | 71.87% | 96.31% | 97.10% | 82.31% |
| 1 | 624 | 605 | 7 | 19 | 98.86% | 96.96% | 99.75% | 97.90% |
| 2 | 311 | 276 | 4 | 35 | 98.57% | 88.75% | 99.87% | 93.40% |
| 3 | 579 | 491 | 116 | 88 | 80.89% | 84.80% | 95.92% | 82.80% |
| 4 | 243 | 223 | 16 | 20 | 93.31% | 91.77% | 99.50% | 92.53% |
| 5 | 284 | 183 | 11 | 101 | 94.33% | 64.44% | 99.65% | 76.57% |
| 6 | 666 | 654 | 39 | 12 | 94.37% | 98.20% | 98.58% | 96.25% |
| 7 | 470 | 467 | 2 | 3 | 99.57% | 99.36% | 99.93% | 99.47% |

</details>

## How it works

Research only. Do not use this model for diagnosis.

Five convolution layers share filters across the image. Three bits store each filter weight. The exporter folds batch normalization into a scale and bias per channel. The classifier adds scores from four rotations of both the image and its reflection, so it can handle changes in orientation without storing more filters.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy torch scikit-learn
python verify.py
```
