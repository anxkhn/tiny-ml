# Banknote authentication by equation

One quadratic rule classifies banknotes from four wavelet statistics. The 148 bytes of Python include all learned parameters. Verified result: 100.0000% accuracy.

![Banknote authentication by equation: worked example](./visual.png)

## Code

[banknote_tiny.py](banknote_tiny.py), 148 bytes including the model parameters and inference code.

```python
def f(x):a,b,c,d=x;return -22575*a-9373*b-17422*c+11486*d+173*a*a+111*a*b-1841*a*c+3098*a*d-495*b*b-786*b*c+710*b*d+126*c*c+2341*c*d+418*d*d>-28364
```

## Source data

[UCI Banknote Authentication](https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt) contains comma-separated variance, skewness, kurtosis, entropy and a binary class label.

## Test data and split

The loader removes 24 duplicate rows from 1,372 before a stratified split with seed 42. It uses 1,078 rows for training, none for validation and 270 for testing. Only training rows determine scaling and rounding.

## Confusion matrix

The linear baseline got 266 of 270 right. The quadratic rule corrected all four errors. Labels use the original UCI codes.

Rows show actual classes. Columns show predictions. Correct: 270 of 270.

| Actual / predicted | 0 | 1 |
| --- | --- | --- |
| 0 | 148 | 0 |
| 1 | 0 | 122 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above (positive class: **1**, negative class: **0**).

| Metric | Value | Definition |
| --- | ---: | --- |
| Test samples (N) | 270 | 270 correct, 0 errors (0.00% error rate) |
| True positives (TP) | 122 | Correctly predicted 1 |
| True negatives (TN) | 148 | Correctly predicted 0 |
| False positives (FP) | 0 | 0 predicted as 1 (FPR: 0.00%) |
| False negatives (FN) | 0 | 1 predicted as 0 (FNR: 0.00%) |
| Accuracy | 100.00% | (TP + TN) / N |
| Balanced accuracy | 100.00% | (Sensitivity + Specificity) / 2 |
| Precision (PPV) | 100.00% | TP / (TP + FP) |
| Recall / Sensitivity (TPR) | 100.00% | TP / (TP + FN) |
| Specificity (TNR) | 100.00% | TN / (TN + FP) |
| Negative predictive value (NPV) | 100.00% | TN / (TN + FN) |
| F1 score (1) | 100.00% | 2 * Precision * Recall / (Precision + Recall) |
| Macro F1 | 100.00% | Unweighted mean of class F1 scores |
| Matthews correlation (MCC) | 1.0000 | Balanced correlation (-1 to +1) |
| Cohen's kappa | 1.0000 | Agreement above chance |

## How it works

A logistic model learns squares and pairwise products as well as linear terms. The exporter folds scaling into the coefficients and rounds them. A single comparison gives the class without computing a probability.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy scikit-learn
python verify.py
```
