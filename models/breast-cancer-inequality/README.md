# Wisconsin breast cancer classification

The model scores cell nucleus measurements with one inequality. The 193 bytes of Python include all learned parameters. Verified result: 98.2456% accuracy.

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

## How it works

Research only. Do not use this model for clinical diagnosis.

The trainer fits logistic regression and absorbs standardization into the learned weights. The exported rule multiplies each measurement by its coefficient, adds the products and compares the sum with a threshold.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy scikit-learn
python verify.py
```
