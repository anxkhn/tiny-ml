# Seven dry bean varieties

474 bytes, 10834 train, 2709 test, 2485 correct, 91.73%.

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
