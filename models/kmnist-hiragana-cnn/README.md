# Kuzushiji-MNIST hiragana classifier

Read cursive hiragana with two-bit convolution kernels. The 1,884-byte file scored 90.89% accuracy.

![Kuzushiji-MNIST hiragana classifier: worked example](./visual.png)

## Code

`kmnist_tiny.py` (1,884 bytes). The file ends without a newline.

```python
import numpy as n,base64;w=(n.frombuffer(base64.b85decode('Vn(8@V(#SyVbX4@X<FGSF=>)*)u-8&wiTpeVi}qmc92JE86_%JKvu2hXeS9q6R?ygt_FLZVw$CjW~gFk8mVQaVWw)5MrFAqhLxp7Dq2}og=)2?WtD5DD2ECmSJkOy1twxpU}~hO9+?4xq+}tg9yO@8mP$n`XjtMxmPzU@s0xwC)}S&ik5k8>`Z!@vDN|TtskMP7_?V*AHbrM`m{p&Nm=2$rS=X#oOj(uy7Ui0iN>-bdd~~6uncj-6YN#ECW*JV&l$e^P%1B0HRtRcWsYzv(%RzN`%Br8p>W!S`1{Tbn)VN9*h(TfICYoBQ7<Or;n`#!6UaMNE+HHxJnC3*>S&B;5+)z@bRhmCZYA9l66&ulNaF$V`4HhOt=t|>0;af4pM|ZjkB%0FMROhSL>xFenWI?`%C^+tL^JJ1`c1Q+L)S6}^nOD(D8ki>}l~7foRat3fVkVG4*uNBw=8%_Tq^UYe>Z)+-q(%-NqGfjFE*l<-QfB4tIjvqIs!`QS>S-roTA;O-rP^j(*_zpiN@{a$=Y3vTs+NSBvMGzVn@ky{Hrbs9eu)UaRoPdhSb%x`gf%;^R<R=3M_Wn;Qk7bvl~$6a8<}Y`R$*BhSt?n&nSQym-sb96`kI#eqo<siYkC?%`|HX!wdIwX?qw>vbrnJyDHZ9KsmYT0($$`r3`69&4vwsCp}U@yIb+a<eqZZWm+xcHzET7lZIJ+Bh@@Ub2EkRW6=Yh_+6GuwxHZ*Ank_6NGumS)o0dk2WmPJurZ!1tWm%S5Qn^cOX;xc$rGeF2nF?8YQJ14|t9w#*q?KhMjYd&l<tv`fy``<mnHp(Pnub$hrgpYjx+$iv5oa4_+Huuui#b@<bx?_Fpb2sF%~9H!Qc9VYRKuji7L_SvnOYd=Y8e=rQba_mvBrrncIZx$@QK=5*_q|(jPY3n)TB^oRtqTUxzTlAmhqHpC7GFJmX?XtW`|~~qE?kvW|@`=`Tvm_X}Mc0O^`TJMV4tMhS_Q+Wn<!09VR2HRy}Hj_QFwZT2h*&OjbG7rCFM3mSUY+<(Qd-sk)uosak~#=1|?4n%seIY8veoXpEPemT6a+MmcG!rImR}V`NsgRi}uTd24!CXeudFVR4#zmZC5>Dh;EQn>Gfx&}WPmb)}k3iM7?+S!i%n=ZIY>n31yOr3#ynYFe9?T9vhN73p<tWLFYYnp)Y_*_v$KV42AonP%zAS&e0=M{Zh)sim4)D)qQZSy^eJTUtcbb#0bXplNJ@)7=_4mXTR)B!c5fxEd*uRjPDZSxTm<Vy}p%YN<9_8KtFXYNl$kf@>N>Dz%lWqBW=`mYbWJWov<^s9I@Nm3@LzrCDC7TPb9AWmRicvh`MGSz5H^rBvA=4`Fp%WDTZe<)>;{;FT^(Am9'),'B')[:,None]//[64,16,4,1]%4-1.5).ravel();v=n.lib.stride_tricks.sliding_window_view;c=lambda x,a,b,k:v(x,(3,3),(1,2)).reshape(len(x),s:=len(x[0])-2,s,-1)@w[a:b].reshape(-1,k);r=lambda x:n.maximum(x-x.mean((1,2,3),keepdims=1),0);p=lambda k,x:r(x[:,:k*2,:k*2].reshape(len(x),k,2,k,2,-1).max((2,4)));predict=lambda X:(c(r(c(p(5,c(p(13,c(v(n.pad(X**.65,1,'wrap'),(28,28)).reshape(9,28,28,1),0,90,10)),90,1350,14)),1350,3114,14)),3114,4374,10)).sum(0).argmax()
```

## Source data

[Kuzushiji-MNIST from CODH and collaborators](https://codh.rois.ac.jp/kmnist/dataset/kmnist/) contains 28 by 28 grayscale scans of handwritten Japanese characters. The ten labels in order are お, き, す, つ, な, は, ま, や, れ and を.

## Test data and split

A NumPy permutation with seed 17 assigns 55,000 official training images to fitting and 5,000 to validation. The trainer uses validation to compare checkpoints and views. The verifier scores all 10,000 official test images individually.

## Confusion matrix

Rows show the true class. Columns show the prediction. Each entry counts test examples.

9,089/10,000 correct (90.89%).

```text
        0    1    2    3    4    5    6    7    8    9
   0  941    8    0    1   27    1    0   16    1    5
   1    2  876   13    1   30    1   57    1   13    6
   2    4    5  856   43   16    8   50    6   10    2
   3    0    2   28  942    3    4   14    1    2    4
   4   10    4    8    9  909    0    8    6   37    9
   5    1   18   30   17    8  857   34    8   22    5
   6    0    5   10    2    6    1  970    4    1    1
   7    7    4    4    4   67    3   16  876    3   16
   8    3   39    4    1   16    4    6    1  915   11
   9    6    7    1    0   22    3    5    5    4  947
```

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 10,000 (9,089 correct, 911 errors) |
| Accuracy | 90.89% |
| Balanced accuracy (macro recall) | 90.89% |
| Macro precision | 91.20% |
| Macro F1 | 90.92% |
| Weighted F1 | 90.92% |
| Matthews correlation (MCC) | 0.8991 |
| Cohen's kappa | 0.8988 |

<details>
<summary>Per-class breakdown (10 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,000 | 941 | 33 | 59 | 96.61% | 94.10% | 99.63% | 95.34% |
| 1 | 1,000 | 876 | 92 | 124 | 90.50% | 87.60% | 98.98% | 89.02% |
| 2 | 1,000 | 856 | 98 | 144 | 89.73% | 85.60% | 98.91% | 87.62% |
| 3 | 1,000 | 942 | 78 | 58 | 92.35% | 94.20% | 99.13% | 93.27% |
| 4 | 1,000 | 909 | 195 | 91 | 82.34% | 90.90% | 97.83% | 86.41% |
| 5 | 1,000 | 857 | 25 | 143 | 97.17% | 85.70% | 99.72% | 91.07% |
| 6 | 1,000 | 970 | 190 | 30 | 83.62% | 97.00% | 97.89% | 89.81% |
| 7 | 1,000 | 876 | 48 | 124 | 94.81% | 87.60% | 99.47% | 91.06% |
| 8 | 1,000 | 915 | 93 | 85 | 90.77% | 91.50% | 98.97% | 91.14% |
| 9 | 1,000 | 947 | 59 | 53 | 94.14% | 94.70% | 99.34% | 94.42% |

</details>

## How it works

The decoder extracts four two-bit weights per byte and subtracts 1.5 to center the four levels around zero. `v` builds sliding windows. `c` reshapes each 3 by 3 patch for a matrix product. `r` subtracts the mean for each view and clips negative responses. `p` takes maxima over 2 by 2 blocks before calling `r`.

`predict` raises pixels to the power 0.65 to lift faint marks. Wraparound padding creates nine shifted views. Four convolutions turn each view into ten scores. Summing across shifts reduces sensitivity to the position of a stroke without storing another network.

## Reproduce

Run from the repository root with Python 3.11 in an active virtual environment. The commands fetch the test files if needed. To retrain, also download the corresponding training pair to the same directory.

```sh
python -m pip install numpy
mkdir -p data/kmnist
for file in kmnist-test-imgs.npz kmnist-test-labels.npz; do
  test -f "data/kmnist/$file" || curl -fL "https://codh.rois.ac.jp/kmnist/dataset/kmnist/$file" -o "data/kmnist/$file"
done
python models/kmnist-hiragana-cnn/verify.py
```
