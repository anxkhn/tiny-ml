# Seven dry bean varieties

474 bytes, 10834 train, 2709 test, 2485 correct, 91.73%.

![Seven dry bean varieties: worked example](./visual.png)

## Code

`beans_tiny.py` is 474 bytes without a trailing newline. `predict(x)` returns a zero-based index in this order: BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SEKER, SIRA.

```python
import numpy as n;predict=lambda x:n.argmax([0,*([[221.02,0.099397,0.04638,13.572,149.6,64.638,19.097,-513.64],[393.21,0.041193,-0.045524,2.1368,284.64,57.96,-48.239,-695.87],[267.07,-0.11187,-0.34765,-13.687,246.28,54.272,-25.51,-426.49],[545.85,0.017042,-0.29,-7.2927,444.08,5.6953,-79.434,-874.11],[-491.27,-0.0015667,-0.20134,-11.438,388.25,19.33,113.34,48.426],[364.78,-0.031227,-0.21434,-7.2917,338.31,30.125,-18.627,-651.03]]@n.r_[1,n.array(x)[[2,3,8,9,10,11,15]]])])
```

## Source data

UCI Dry Bean, by Murat Koklu and Ilker Ali Ozkan. The ZIP includes an ARFF file with measurements from images of 13,611 beans. [Source](https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip)

## Test data and split

Keep the first occurrence of each distinct set of 16 measurements before splitting. This removes 68 repeats. The stratified 80/20 split (seed 42) gives 10834 train and 2709 test rows. Only training rows go into `fit`. The verifier checks that no input appears on both sides.

## Confusion matrix

Rows are the recorded labels. Columns are the predictions from `beans_tiny.py`.

| Actual / predicted | BARBUNYA | BOMBAY | CALI | DERMASON | HOROZ | SEKER | SIRA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BARBUNYA | 236 | 0 | 18 | 0 | 0 | 4 | 7 |
| BOMBAY | 0 | 104 | 0 | 0 | 0 | 0 | 0 |
| CALI | 8 | 0 | 307 | 0 | 5 | 2 | 4 |
| DERMASON | 0 | 0 | 0 | 645 | 0 | 13 | 51 |
| HOROZ | 1 | 0 | 13 | 5 | 350 | 0 | 3 |
| SEKER | 8 | 0 | 1 | 5 | 0 | 383 | 9 |
| SIRA | 1 | 0 | 1 | 45 | 8 | 12 | 460 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 2,709 (2,485 correct, 224 errors) |
| Accuracy | 91.73% |
| Balanced accuracy (macro recall) | 92.84% |
| Macro precision | 92.92% |
| Macro F1 | 92.86% |
| Weighted F1 | 91.74% |
| Matthews correlation (MCC) | 0.9001 |
| Cohen's kappa | 0.9000 |

<details>
<summary>Per-class breakdown (7 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BARBUNYA | 265 | 236 | 18 | 29 | 92.91% | 89.06% | 99.26% | 90.94% |
| BOMBAY | 104 | 104 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| CALI | 326 | 307 | 33 | 19 | 90.29% | 94.17% | 98.62% | 92.19% |
| DERMASON | 709 | 645 | 55 | 64 | 92.14% | 90.97% | 97.25% | 91.55% |
| HOROZ | 372 | 350 | 13 | 22 | 96.42% | 94.09% | 99.44% | 95.24% |
| SEKER | 406 | 383 | 31 | 23 | 92.51% | 94.33% | 98.65% | 93.41% |
| SIRA | 527 | 460 | 74 | 67 | 86.14% | 87.29% | 96.61% | 86.71% |

</details>

## How it works

Pass the 16 values in ARFF order as a list. The model uses the two axis lengths, extent, solidity, roundness, compactness and the fourth shape factor. Training folds the scaling into the logistic regression coefficients. Subtracting the BARBUNYA score leaves six rows of weights.

## Reproduce

From this folder, run the commands below. `verify.py` checks the shipped file against a fresh fit before scoring it. `train.py` rebuilds the file. The first run uses `curl` to cache the download in the sibling `tiny-classifiers/data` directory.

```sh
python -m pip install numpy==2.4.6 scikit-learn==1.9.1
python verify.py
python train.py
python verify.py
```
