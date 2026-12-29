# Wearable activity recognition

Identify six activities from smartphone sensor features. The 398-byte file scored 94.30% accuracy.

## Code

`har_sub1kb.py` (398 bytes). The file ends without a newline.

```python
from numpy import *
def predict(x):return 1+(([*b'mgfZ/#OL;B2M*0e69kR9)X3epoKShjWjVpK:n24dl:Fphpg!+!h1*:&lon7Y!"]R!hd[h[MRCQ:Sg0"> lZ$xXf/[`TLmg(39eX^_nmgo__`!<]m.7:)%^"pgd2k$.):!m*im$`3_2V4cU.G$(a2&_p))p$*n$mxmox&p)(!"(1pm.xhn)%)o&l#*)0=p1B[']//9**c_[:2]%9).reshape(6,-1)@x[cumsum(array([*b')-"$(!#!(!"!"!!%!&4#*!!!-7$$\'#\'-#!#!\'#!#-=#!=6d"!%g"#!(K"#&*#,4!'])-32)]+[-2,11,-1,-7,-10,16]).argmax()
```

## Source data

[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip) provides 561 accelerometer and gyroscope features per window. The model expects that feature vector. IDs 1 through 6 mean walking, walking upstairs, walking downstairs, sitting, standing and lying down.

## Test data and split

UCI assigns 7,352 windows to training and 2,947 to testing. The verifier checks that subject IDs never cross the split. Optional four-fold validation groups training windows by person. The final fit uses all training windows and reserves none for validation.

## Confusion matrix

Rows show the true class. Columns show the prediction. Each entry counts test examples.

2,779/2,947 correct (94.30%).

```text
        1    2    3    4    5    6
   1  480    6   10    0    0    0
   2   27  443    1    0    0    0
   3    9    9  402    0    0    0
   4    0    3    0  419   69    0
   5    1    0    0   33  498    0
   6    0    0    0    0    0  537
```

## How it works

The trainer repeatedly drops features with small coefficient norms until 64 remain. `cumsum` recovers their column indices from one-byte gaps. The first byte string stores two base-nine weights per byte. Integer division and remainder restore six rows of 64 weights.

The matrix product scores the selected features. Six biases adjust the scores, and adding one to `argmax` restores the UCI label. Feature selection saves space twice: the model stores fewer coefficients and shorter lists of column indices.

## Reproduce

Run from the repository root with Python 3.11 in an active virtual environment. The verifier downloads missing data into `data/` at the repository root.

```sh
python -m pip install numpy requests scikit-learn
python models/wearable-activity-har/verify.py
```
