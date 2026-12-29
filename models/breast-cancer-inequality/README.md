# Wisconsin breast cancer classification

The model scores cell nucleus measurements with one inequality. The 193 bytes of Python include all learned parameters. Verified result: 98.2456% accuracy.

![Wisconsin breast cancer classification: worked example](./visual.png)

## Code

[cancer_tiny.py](cancer_tiny.py), 193 bytes including the model parameters and inference code.

```python
def f(x):return sum(i*j for i,j in zip(x,[-.289,-.254,-.0391,-.00313,-31,24,-15,-36,-12,54,-8,.879,-.545,-.0448,-101,70,11,-142,82,313,-.396,-.401,-.0459,-.00345,-67,.548,-8,-28,-29,-19]))>-69
```

## Source data

The [Wisconsin Diagnostic Breast Cancer dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) comes with scikit-learn. Each row has 30 numeric features from a fine needle aspirate and a binary diagnosis.

## Test data and split

The stratified split uses seed 42: 455 training rows, no validation rows and 114 test rows. Standardization, fitting and coefficient rounding use training rows only.

## Confusion matrix

Malignant is the positive class. The model missed one malignant case and flagged one benign case as malignant.

Rows show actual classes. Columns show predictions. Correct: 112 of 114.

| Actual / predicted | Malignant (0) | Benign (1) |
| --- | --- | --- |
| Malignant (0) | 41 | 1 |
| Benign (1) | 1 | 71 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above (positive class: **Benign (1)**, negative class: **Malignant (0)**).

| Metric | Value | Definition |
| --- | ---: | --- |
| Test samples (N) | 114 | 112 correct, 2 errors (1.75% error rate) |
| True positives (TP) | 71 | Correctly predicted Benign (1) |
| True negatives (TN) | 41 | Correctly predicted Malignant (0) |
| False positives (FP) | 1 | Malignant (0) predicted as Benign (1) (FPR: 2.38%) |
| False negatives (FN) | 1 | Benign (1) predicted as Malignant (0) (FNR: 1.39%) |
| Accuracy | 98.25% | (TP + TN) / N |
| Balanced accuracy | 98.12% | (Sensitivity + Specificity) / 2 |
| Precision (PPV) | 98.61% | TP / (TP + FP) |
| Recall / Sensitivity (TPR) | 98.61% | TP / (TP + FN) |
| Specificity (TNR) | 97.62% | TN / (TN + FP) |
| Negative predictive value (NPV) | 97.62% | TN / (TN + FN) |
| F1 score (Benign (1)) | 98.61% | 2 * Precision * Recall / (Precision + Recall) |
| Macro F1 | 98.12% | Unweighted mean of class F1 scores |
| Matthews correlation (MCC) | 0.9623 | Balanced correlation (-1 to +1) |
| Cohen's kappa | 0.9623 | Agreement above chance |

## How it works

Research only. Do not use this model for clinical diagnosis.

The trainer fits logistic regression and absorbs standardization into the learned weights. The exported rule multiplies each measurement by its coefficient, adds the products and compares the sum with a threshold.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy scikit-learn
python verify.py
```
