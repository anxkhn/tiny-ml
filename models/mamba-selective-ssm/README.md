# Selective state space memory

The model recalls a marked symbol after a stream of distractors. The 297 bytes of Python include all learned parameters. Verified result: 100.0000% accuracy.

![Selective state space memory: worked example](./visual.png)

## Code

[mamba_ssm_tiny.py](mamba_ssm_tiny.py), 297 bytes including the model parameters and inference code.

```python
import numpy as n,base64
w=n.frombuffer(base64.b85decode(b'78Vr~IsgCw002NfKR!Jwg@c5G'),"b")*0.037
X=n.c_[n.tile(n.eye(4),(2,1)),n.arange(8)//4]
def f(s):
 h=0
 for x in X[list(s)]:
  d=n.logaddexp(0,x@w[:5]+w[5])
  h=n.exp(-d*n.exp(w[16:]))*h+d*(x@w[6:11])*x[:4]
 return ((x@w[11:16])*h).argmax()
```

## Source data

[tasks.py](tasks.py) creates integer sequences. A token from 0 to 3 carries a payload. Adding 4 marks the one payload to remember. No download is required.

## Test data and split

Training draws 140,800 streams of length 16 to 32. The linear baseline uses 4,096 new length-24 streams to choose its decay. Test seed 971 generates 2,000 streams each at lengths 64, 128 and 256. Training never sees these lengths.

## Confusion matrix

At lengths 64, 128 and 256 the selective model recalled every symbol. The fixed-decay baseline got 594, 569 and 535 correct out of 2,000 at each length.

Rows show actual classes. Columns show predictions. Correct: 6,000 of 6,000.

| Actual / predicted | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| 0 | 1465 | 0 | 0 | 0 |
| 1 | 0 | 1492 | 0 | 0 |
| 2 | 0 | 0 | 1518 | 0 |
| 3 | 0 | 0 | 0 | 1525 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 6,000 (6,000 correct, 0 errors) |
| Accuracy | 100.00% |
| Balanced accuracy (macro recall) | 100.00% |
| Macro precision | 100.00% |
| Macro F1 | 100.00% |
| Weighted F1 | 100.00% |
| Matthews correlation (MCC) | 1.0000 |
| Cohen's kappa | 1.0000 |

<details>
<summary>Per-class breakdown (4 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,465 | 1,465 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 1 | 1,492 | 1,492 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 2 | 1,518 | 1,518 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 3 | 1,525 | 1,525 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |

</details>

## How it works

The input controls how much the state decays and how strongly the model writes to it. The marker lets the model keep one payload while ignoring later symbols. This small Mamba-style recurrence needs four state values and 20 signed byte parameters.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy torch
python verify.py
```
