# Bonsai projected tree

Recognizes a digit from its pen trajectory. The **596-byte** model achieved **98.590268% accuracy**.

![Bonsai projected tree: worked example](./visual.png)

## Code

[`bonsai_tiny.py`](bonsai_tiny.py) contains 596 bytes including line breaks.

```python
import numpy as n
p=n.array([(ord(c)-35)//d%9-4 for c in r"XKM0[2\QNceUCX8IHW98c]ZS:^n/BB]mKXMZ8U2._-fV1JAi[^TWTWN.e?J][]jCj8S^RYeZBiA^C[QHK@KJQLSphd/@1[I?2VQT]JM]$MBD9SApLTB^68Q9SCAJ9^J_dHEAZU_IKPK<VYfB;8]JKf?UJDA%BaA3UM;UU%TegT&Ig,C@]K]R^;7UWfLhJLZ:KKO7@BLZQZBg_XRd(-B90AM/CHB\U0^BK8ffNM75LR`JJ1ENLI?A)8MC9`&U%MIBo\&0ULlJ1T/Ia:^9I7:I/h@[\^/?EO8G@BP@VI/>TWYSLDDRUPK^@^>iUIo?GoU[STURVP?71BoA(9'1CKSHnHrJ^T'" for d in(1,9)])[:-1].reshape(77,9)
def predict(x):
 z=(x/50-1)@p[:16]/4
 w,v=(p[17:]@z.T).reshape(3,2,10,-1).swapaxes(0,1)
 a,b,c=w*n.tanh(v/3)
 return(a+n.where(z@p[16]>0,c,b)).argmax(0)
```

## Source data

[UCI PenDigits](https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip) records tablet strokes as eight pairs of coordinates. Each comma-separated row ends with a digit label.

## Test data and split

The loader joins `pendigits.tra` and `pendigits.tes`, then draws a stratified split with seed 42. Training uses 8,793 rows, validation uses none and testing uses 2,199. Writers can appear on both sides. The original writer-independent split measures a different task.

## Confusion matrix

Rows give the true class. Columns give the prediction.

| Actual / predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 228 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| 1 | 0 | 221 | 6 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 1 | 228 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3 | 0 | 0 | 1 | 209 | 0 | 0 | 0 | 0 | 0 | 1 |
| 4 | 1 | 0 | 0 | 0 | 227 | 0 | 1 | 0 | 0 | 0 |
| 5 | 0 | 1 | 0 | 1 | 0 | 208 | 0 | 0 | 0 | 1 |
| 6 | 1 | 0 | 0 | 0 | 0 | 0 | 210 | 0 | 0 | 0 |
| 7 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | 223 | 0 | 2 |
| 8 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 2 | 207 | 1 |
| 9 | 0 | 0 | 0 | 0 | 1 | 2 | 0 | 1 | 0 | 207 |

Correct: 2,168 of 2,199.

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 2,199 (2,168 correct, 31 errors) |
| Accuracy | 98.59% |
| Balanced accuracy (macro recall) | 98.59% |
| Macro precision | 98.61% |
| Macro F1 | 98.60% |
| Weighted F1 | 98.59% |
| Matthews correlation (MCC) | 0.9843 |
| Cohen's kappa | 0.9843 |

<details>
<summary>Per-class breakdown (10 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 229 | 228 | 2 | 1 | 99.13% | 99.56% | 99.90% | 99.35% |
| 1 | 229 | 221 | 3 | 8 | 98.66% | 96.51% | 99.85% | 97.57% |
| 2 | 229 | 228 | 8 | 1 | 96.61% | 99.56% | 99.59% | 98.06% |
| 3 | 211 | 209 | 4 | 2 | 98.12% | 99.05% | 99.80% | 98.58% |
| 4 | 229 | 227 | 1 | 2 | 99.56% | 99.13% | 99.95% | 99.34% |
| 5 | 211 | 208 | 3 | 3 | 98.58% | 98.58% | 99.85% | 98.58% |
| 6 | 211 | 210 | 1 | 1 | 99.53% | 99.53% | 99.95% | 99.53% |
| 7 | 228 | 223 | 4 | 5 | 98.24% | 97.81% | 99.80% | 98.02% |
| 8 | 211 | 207 | 0 | 4 | 100.00% | 98.10% | 100.00% | 99.04% |
| 9 | 211 | 207 | 5 | 4 | 97.64% | 98.10% | 99.75% | 97.87% |

</details>

## How it works

The tree projects 16 coordinates into nine dimensions. One sign test chooses a child. The root and that child each multiply a linear score by a bounded tanh response. Training rounds weights to nine levels, so a single character can store two weights.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model. Running `train_pen.py` separately writes both the Bonsai and SVM models. Skip the download if you already have the files in the paths below.

```sh
python -m pip install numpy scikit-learn
mkdir -p data
curl -fL 'https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip' -o data/pen.zip
python verify.py
```

Compare the output with [the recorded run](results.txt).
