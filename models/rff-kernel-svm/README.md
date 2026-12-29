# Random Fourier feature SVM

Classifies pen strokes with a nonlinear decision boundary. The **881-byte** model achieved **98.863120% accuracy**.

## Code

[`rff_svm_tiny.py`](rff_svm_tiny.py) contains 881 bytes including line breaks.

```python
import numpy as n,base64 as b
r=n.random.default_rng(42)
w=r.normal(size=(16,416))/105
h=r.uniform(0,2*n.pi,416)
a=n.unpackbits(n.frombuffer(b.b85decode('m`@aF-iPHg73TOdQ}SaolzDMp>I=pt#WInm4k_3%sgC&uoYZDsF<5kXQ*x??dhr$O1C;8uW%-FsCyngLeh-gWZR~KuG2bPl_O^9B1mUZpGRb7<ZaOt-r=ll68b`3D_(bXUI?E!WdMy_fbA~&(iIY3ho?zo)h&@fm<Hm;#Gw{*R96)(Yru?)<IdL-B=&>@b%VjE$iz%#sR(4-ZX+|94J}Ecdhob51X;4NN8BDloshTgAUKe<>ib#2LBb_N*b8zaeE1e+gQ70K2!ENc5i^r2E@Dwm#)EA?#q2+^(4K1W3S?msW<(^EPg{F%dRXb7fyByqM1KCn)d7-pdIl-)6>W;H9rEWit-&3&hs~U+$Im(Rdu@^7n$qdrnUf5xkeRM@h#XD58T~m20nH|~@oO90_QKfkAsJCUcWyn5SOJ7FDZEaY0XEkb}<)Y$J+Ec{rs&8VkykdN9kKyUm(H#B<vWQQ7SNDqel}|(3k;8EL6Wm8I?{d5|gk5k3&t4VfcVOi#-IDXnqCMb|JD_>uQ2O!Fe<4$(i=<(p>~>M&G|nH4iqv7*TU&$~#+dX{nfX2#WlcIKR6B6xHS?ZGA5NSTmZ@z6ns{Sj*@l=#rkrZwVz8mA<>-V-bj+NJoi?!DkDAEr%qEN;8q6^tiwqk<>Y#kD'),'B')).reshape(-1,10)*2.-1
def predict(x):return(n.cos(x@w+h)@a).argmax(1)
```

## Source data

[UCI PenDigits](https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip) records tablet strokes as eight pairs of coordinates. Each comma-separated row ends with a digit label.

## Test data and split

The loader joins `pendigits.tra` and `pendigits.tes`, then draws a stratified split with seed 42. Training uses 8,793 rows, validation uses none and testing uses 2,199. Writers can appear on both sides. The original writer-independent split measures a different task.

## Confusion matrix

Rows give the true class. Columns give the prediction.

| Actual / predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 228 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| 1 | 0 | 218 | 7 | 2 | 0 | 0 | 0 | 1 | 0 | 1 |
| 2 | 0 | 1 | 227 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| 3 | 0 | 0 | 1 | 209 | 0 | 0 | 0 | 1 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 | 227 | 0 | 1 | 1 | 0 | 0 |
| 5 | 0 | 0 | 0 | 1 | 0 | 210 | 0 | 0 | 0 | 0 |
| 6 | 0 | 0 | 0 | 0 | 0 | 0 | 211 | 0 | 0 | 0 |
| 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 227 | 0 | 1 |
| 8 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 209 | 0 |
| 9 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 1 | 0 | 208 |

Correct: 2,174 of 2,199.

## How it works

A fixed random seed regenerates 416 cosine features that approximate a Gaussian kernel. Training minimizes squared hinge loss while moving the readout toward binary weights. The exported SVM needs only one bit per class weight and stores no support vectors.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model. Running `train_pen.py` separately writes both the Bonsai and SVM models. Skip the download if you already have the files in the paths below.

```sh
python -m pip install numpy scikit-learn
mkdir -p data
curl -fL 'https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip' -o data/pen.zip
python verify.py
```

Compare the output with [the recorded run](results.txt).
