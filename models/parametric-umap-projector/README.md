# Parametric UMAP projector

Maps optical digits to a plane for a five-neighbor test. The **694-byte** model achieved **97.222222% 5-NN accuracy**.

![Parametric UMAP projector preview](umap_2d.png)

## Code

[`parametric_umap_tiny.py`](parametric_umap_tiny.py) contains 694 bytes including line breaks.

```python
import numpy as n
w=n.array([(ord(c)-35)//d%4-1.5 for c in r"8LHLM8=;W&20#GI-S&94L=.?DD@%Y6@R]4A@S&11T6$_S&6#'03H#*#5W#W&$?Z;SN:%J-RLQJH4X9<;<B1=S*G]X&#Wa*CPD)\Q43W)3&?,N:57;<@D5%7@-8S_.`>a'_;&L(R<0#9M0<U$SbR6J+3@^*(8*#2/$7T&'#C:'O>#CH-$RNH_X6$L=_>[GBA@]:<$.#N[1KS&T6?:7@T3';I==I=IQ4S&b33Q7_bMO'5,)KZRD=a.MB3I7aH`CL'E2b2C9<H9HM=*'4-53HUD2+-5A<#&B`3`*ODR*'2@BMa1,4A^=A<&GF_:)(S$7_$)0;T76C9#.`-#aM7T+`D6\@K(Q&3bZH>$'<X`3`S48@2#-??_-#$G3ZD)?`#NPP._G33(M-27#IT`T:;EX<1J2_?^J5\&9)ZE#7#DTR3#3&#" for d in(1,4,16)])[:-1].reshape(64,20)
b=n.array([ord(c)-65 for c in 'MEB,Q]OTWlZamUnP;a>[QCZB0K1Sihl`]UZRdOhD']).reshape(20,2)/3
def project(x):
 h=n.exp(x@w*(1.2/16))
 return h@b/h.sum(1,keepdims=True)
```

## Source data

[UCI Optical Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) supplies the 8 by 8 grayscale images in `load_digits`. Each row has 64 intensity values and a label.

## Test data and split

A stratified split with seed 42 assigns 1,437 examples to training and 360 to testing. The final fit holds out no separate validation rows. The trainer records earlier inner splits 5, 6 and 7 for softmax tuning but gives no validation counts. Only training labels shape the graph and fit the neighbor classifier. The plot shows test points.

## Confusion matrix

Rows give the true class. Columns give the prediction.

| Actual / predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 34 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| 1 | 0 | 35 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 1 | 34 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3 | 0 | 0 | 0 | 37 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 | 35 | 0 | 1 | 0 | 0 | 0 |
| 5 | 0 | 0 | 0 | 0 | 0 | 37 | 0 | 0 | 0 | 0 |
| 6 | 0 | 1 | 0 | 0 | 0 | 0 | 35 | 0 | 0 | 0 |
| 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36 | 0 | 0 |
| 8 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 32 | 0 |
| 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 35 |

Correct: 350 of 360. Test trustworthiness at five neighbors was 0.9330934343434344. A two-component PCA projection with the same neighbor rule got 220 of 360 correct.

## How it works

A supervised training graph connects nearby examples of the same digit. A 64-to-20 layer learns to place similar examples together. The output averages 20 learned points with softmax weights. Four possible input weights let the export pack three per character. The byte count excludes the separate 5-NN classifier and its training points.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model.

```sh
python -m pip install numpy scikit-learn pillow
python verify.py
```

Compare the output with [the recorded run](results.txt).
