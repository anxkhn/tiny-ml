# Digit generation by diffusion

Draws an 8x8 digit from noise. The 1791-byte model scored 100.00% recognition.

![Digit generation by diffusion](ddpm_preview.png)

## Code

[ddpm_tiny.py](ddpm_tiny.py), 1791 bytes.

```python
import numpy as n,base64
w=n.unpackbits(n.frombuffer(base64.b85decode(b'2GRun1M1~=GF=MJi!pZO8<+=D1=|zh$zmf|2+k)VZNM#%3uF$j6^Mz@9B>5|B0;0bEuafP2HAy*#n2;g2NnV`tjH~x3f2a%6Nrgo8*m7f2N9ltJwOWP1OAaefM3`<<PP|Oen2Z&08W8hr8nhSc_`jM7mx(#0Wl8{1Ly+#08ao5VgPvnuh2dJ0O~-W5ci>7=q`8xegGGs1E~j60sR2KKrP4%VgmR8z91clJ1`#9gyjGm01Kc6patxV@AD5*4z>depb+Q)SO9qd_l!Ml6XF-Sgw9|EkOI&H=z(;MO{)cLLAS7)$O9<`WESiNc4QTD7a$(g1r{I^hymgOw1Ixq-E0$L7MX&UARSNz+(`pN8_ZAOH~3ALpbf+a*a2z)4-nnN-<Sqy4zig`preog*Z~HyB9IBQ6M9XzpjD(DNDI&bnSfq|Uq}yl9+L!)fC<<D%z*+x($G(-0OSC<0R2SiS)Y8}zK|9`1BeE|1LYH<g<~nT?C1T0tpFVW0b~Hw0P!g1Bbh$t+Y;Y^1<(Re0_+o@P4x7CY>S={A0P`r3lc`ACDYCOvp0A_w19H}EI>DWpV66!0q6iXAOX+<^Z@LD4|-0`6VL&8$XjSZFA!CvJ&+RYm#vlBA#Io_x<C&A-e6q_H)@ymC*c8a04m}DSpe=JUceUWPK^bTA#0#0s(=DQ%E(`s0@4KRfw2JnSYFJJgF!Rw8|eYi0q_9v09?=)?8V7Y^OOm)0%8O3fw2JS0AExN*D*A-3G)Xq1jGT50OUwtY)@uUYP1{j2O<Q-0hj>d06Iob*FkBN8}SQzM3)dlpckq)`hw5^asWC22HiyWVVIEOu>{xvbbxFC9DoLIL(<?#uopZN{DOIa9snG`2Ykh|vkJr!Xb*hL+7NUAEI=3J4Y~kUggx^&W=qHcFaTBn4(JY(6`i16P!m86l!IMBJxB&<4zneZsM}};dI7HxYsd@W0q6qH5bMM(m=j_SP61-52XhX>2G$X6q%D{aWCoT4oTNRF3e*;ohl-@#;1Bi%ZxNZyEvN?UR<9@1$$g;(<N#QJYycd94^|GB6P@HeasZlu0<#jxJ*fcCLDEyJ(Es}ptUwNc1z-aZ4?+%d1yrETu>~r?0no{GJ+lu~4wi+B<mtK!On?TU+sHkb'),'B')).reshape(-1,3)@[4,2,1]
m=n.pad(w.reshape(-1,6),((0,0),(1,1))).reshape(10,5,64)/3.5-1
B=n.linspace(.001,.16,100)
def generate(c,seed=None,trace=False):
 u=m[n.atleast_1d(c)]
 r=n.random.default_rng(seed).standard_normal
 x=r((len(u),64))
 h=[x]
 for b,a in zip(B[::-1],(1-B).cumprod()[::-1]):
  d=x[:,None]-a**.5*u
  v=1-.94*a
  l=-(d*d).sum(2)/(2*v)
  p=n.exp(l-l.max(1,keepdims=True))
  e=((p/p.sum(1,keepdims=True))[:,None]@d)[:,0]*(1-a)**.5/v
  x=(x-b*e/(1-a)**.5)/(1-b)**.5
  if b>B[0]:x+=r(x.shape)*b**.5
  if trace:h.append(x)
 return ((n.array(h) if trace else x)+1).clip(0,2)/2
```

## Source data

The [UCI handwritten digits archive](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip) includes 1,797 test images. This experiment uses that subset through `load_digits`. Each row contains 64 pixel counts from 0 to 16 and a digit label.

## Test data and split

[data_split.py](data_split.py) divides pixel values by 16 and stratifies by digit with seed 42. It assigns 1,437 images to training, none to validation and 360 to testing. Writers can appear on both sides. The generator and a separate support vector classifier (C=10) fit only the training images. The classifier also scores 500 fresh samples, 50 per requested digit, with seed 910273.

## Confusion matrix

Rows show the requested label. Columns show the prediction. The diagonal accounts for 500 of 500 examples.

| Requested | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 50 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 50 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 50 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3 | 0 | 0 | 0 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 | 50 | 0 | 0 | 0 | 0 | 0 |
| 5 | 0 | 0 | 0 | 0 | 0 | 50 | 0 | 0 | 0 | 0 |
| 6 | 0 | 0 | 0 | 0 | 0 | 0 | 50 | 0 | 0 | 0 |
| 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 50 | 0 | 0 |
| 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 50 | 0 |
| 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 50 |

The classifier scored 99.4444% on the 360 real test digits. The matrix measures how often it recognized the requested digit in generated images. It does not measure visual realism.

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 500 (500 correct, 0 errors) |
| Accuracy | 100.00% |
| Balanced accuracy (macro recall) | 100.00% |
| Macro precision | 100.00% |
| Macro F1 | 100.00% |
| Weighted F1 | 100.00% |
| Matthews correlation (MCC) | 1.0000 |
| Cohen's kappa | 1.0000 |

<details>
<summary>Per-class breakdown (10 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 50 | 50 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 1 | 50 | 50 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 2 | 50 | 50 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 3 | 50 | 50 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 4 | 50 | 50 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 5 | 50 | 50 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 6 | 50 | 50 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 7 | 50 | 50 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 8 | 50 | 50 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 9 | 50 | 50 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |

</details>

## How it works

Training starts with five cluster centers per digit and adjusts them to predict noise. The export keeps three bits per pixel and drops the two outer columns. At each of 100 reverse steps, the sampler weights the centers by how well they explain the current image. A fresh noise draw lets the same label produce different strokes.

## Reproduce

Run these commands from this folder in a Python 3.11 virtual environment. Leave assertions enabled.

```sh
python -m pip install numpy==2.4.6 scikit-learn==1.9.1 pillow==13.0.0
python verify.py
```

The verifier checks the saved export. [train_ddpm.py](train_ddpm.py) contains the training code.
