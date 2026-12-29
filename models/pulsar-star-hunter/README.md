# Pulsar candidates in HTRU2

Distinguishes pulsar candidates from radio noise. The 225-byte model scored 98.184358% accuracy.

![Pulsar candidates in HTRU2: worked example](./visual.png)

## Code

[pulsar_tiny.py](pulsar_tiny.py), 225 bytes.

```python
def f(x):
 r=-20
 for i in range(0,50,10):
  *w,v=map(ord,'AFAROPLOzCWGcFQHQM4^MG$ePIVNz0\\L[YFUS@*bZW2BN@3SS8'[i:i+10]);z=sum((a-78)*b/c for a,b,c in zip(w,[*x,1],[50,20,1,5,10,20,5,50,1]));r+=(v-78)*z/(11+abs(z))
 return r
```

## Source data

The [HTRU2 archive at UCI](https://archive.ics.uci.edu/static/public/372/htru2.zip) contains a CSV from the High Time Resolution Universe Southern survey. Each row gives four statistics of the pulse profile, four of the dispersion curve and a binary label.

## Test data and split

Training: 14,318. Separate validation: 0. Test: 3,580. The loader removes repeated eight-feature vectors before a stratified 80/20 split with seed 42. The CSV lacks source identifiers, so observations of one source could appear on both sides.

## Confusion matrix

Rows show the actual label. Columns show the prediction. The diagonal accounts for 3,515 of 3,580 examples.

| Actual | Noise | Pulsar |
| --- | --- | --- |
| Noise | 3234 | 18 |
| Pulsar | 47 | 281 |

Balanced accuracy: 92.558613%. F1 for the positive class (pulsar): 89.633174%.

### Detailed classification metrics

Computed directly from the held-out confusion matrix above (positive class: **Pulsar**, negative class: **Noise**).

| Metric | Value | Definition |
| --- | ---: | --- |
| Test samples (N) | 3,580 | 3,515 correct, 65 errors (1.82% error rate) |
| True positives (TP) | 281 | Correctly predicted Pulsar |
| True negatives (TN) | 3,234 | Correctly predicted Noise |
| False positives (FP) | 18 | Noise predicted as Pulsar (FPR: 0.55%) |
| False negatives (FN) | 47 | Pulsar predicted as Noise (FNR: 14.33%) |
| Accuracy | 98.18% | (TP + TN) / N |
| Balanced accuracy | 92.56% | (Sensitivity + Specificity) / 2 |
| Precision (PPV) | 93.98% | TP / (TP + FP) |
| Recall / Sensitivity (TPR) | 85.67% | TP / (TP + FN) |
| Specificity (TNR) | 99.45% | TN / (TN + FP) |
| Negative predictive value (NPV) | 98.57% | TN / (TN + FN) |
| F1 score (Pulsar) | 89.63% | 2 * Precision * Recall / (Precision + Recall) |
| Macro F1 | 94.32% | Unweighted mean of class F1 scores |
| Matthews correlation (MCC) | 0.8875 | Balanced correlation (-1 to +1) |
| Cohen's kappa | 0.8864 | Agreement above chance |

## How it works

Five hidden units scale the measurements and apply a softsign function. Large input values saturate, which limits their influence. The export stores weights as character codes and uses a positive score for a pulsar. The score is uncalibrated.

## Reproduce

Run these commands from this folder in a Python 3.11 virtual environment. Leave assertions enabled.

```sh
python -m pip install numpy==2.4.6 scikit-learn==1.9.1
python verify.py
```

The verifier checks the saved export. [train_catalogs.py](train_catalogs.py) contains the training code.
