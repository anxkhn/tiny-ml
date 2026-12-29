# Kepler objects of interest

Separates confirmed planets from false positives. The 798-byte model scored 97.146649% accuracy.

![Kepler objects of interest: worked example](./visual.png)

## Code

[exoplanet_tiny.py](exoplanet_tiny.py), 798 bytes.

```python
import numpy as n,base64
def g(x):
 a=n.asarray(x).T
 return n.nan_to_num(n.log(n.maximum(abs(n.array([*a,a[11]/a[12],a[13]/a[14],a[8]/a[7],a[6]/a[8],a[1]/a[0]**(1/3)]).T),1e-6)),nan=-3,posinf=10)
def f(x):
 p=n.frombuffer(base64.b85decode('77jx7;14AhBJL*l@%r$!`v6l78v+Ff3jGHX2p$g)6BQU89ViqF5eqpM2o(qf1QZeu3<n|a69Ezx*#Ge1=k(Vi-Q*t?6Yk6k)BNJ$+y&XP0Qn3M784j0`3D{T3FGhy4gTZ?{`&L%1u6u-=J?70Ni*RS<^cc@1`zu4@8o9L1P9*q(H8kUwFM33{uvbW3<&%%HSz@Z9RB%1%RAxq>F@phD6YN?|NAW$8RX&$>jvp1_x<SM8u1YS;r817CJ^Qo4#oZl2gRtb3LO{b9O&~F?f}H|1LNM*5e}%iCIb!n85{ix_5b<{<P_!w<n#C5*y;5I?Ed)V-3s*%_Wu0$-tYhk?Cb9C0^kI(7bN@$@emXG6G0~F{P^(!*bV~>BkSnP@(=?v790f-_0SRz)EGJR;v(!OCIsx=^7RqY45Rw)H1gTO?fMDV@!JI4'),'i1')
 m,s=p[:54].reshape(2,-1)/10
 w=p[54:].reshape(10,-1)/30
 return n.tanh((g(x)-m)/s@w[:,:-2].T+w[:,-2])@w[:,-1]+-53/30
```

## Source data

The [NASA Exoplanet Archive cumulative KOI table](https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+cumulative&format=csv) is a CSV. [catalogs.py](catalogs.py) lists the 22 input columns and checks the snapshot hash. If NASA updates the table, verification requires the matching snapshot in `../../data/koi/cumulative.csv`.

## Test data and split

Training: 6,080. Separate validation: 0. Test: 1,507. The loader excludes unresolved candidates. A group shuffle with seed 42 reserves 20% of host IDs for testing. It checks that neither hosts nor identical feature rows cross the split. Only training rows set the feature scales.

## Confusion matrix

Rows show the actual label. Columns show the prediction. The diagonal accounts for 1,464 of 1,507 examples.

| Actual | False positive | Confirmed |
| --- | --- | --- |
| False positive | 955 | 32 |
| Confirmed | 11 | 509 |

Balanced accuracy: 97.321234%. F1 for the positive class (confirmed): 95.947220%.

### Detailed classification metrics

Computed directly from the held-out confusion matrix above (positive class: **Confirmed**, negative class: **False positive**).

| Metric | Value | Definition |
| --- | ---: | --- |
| Test samples (N) | 1,507 | 1,464 correct, 43 errors (2.85% error rate) |
| True positives (TP) | 509 | Correctly predicted Confirmed |
| True negatives (TN) | 955 | Correctly predicted False positive |
| False positives (FP) | 32 | False positive predicted as Confirmed (FPR: 3.24%) |
| False negatives (FN) | 11 | Confirmed predicted as False positive (FNR: 2.12%) |
| Accuracy | 97.15% | (TP + TN) / N |
| Balanced accuracy | 97.32% | (Sensitivity + Specificity) / 2 |
| Precision (PPV) | 94.09% | TP / (TP + FP) |
| Recall / Sensitivity (TPR) | 97.88% | TP / (TP + FN) |
| Specificity (TNR) | 96.76% | TN / (TN + FP) |
| Negative predictive value (NPV) | 98.86% | TN / (TN + FN) |
| F1 score (Confirmed) | 95.95% | 2 * Precision * Recall / (Precision + Recall) |
| Macro F1 | 96.87% | Unweighted mean of class F1 scores |
| Matthews correlation (MCC) | 0.9379 | Balanced correlation (-1 to +1) |
| Cohen's kappa | 0.9375 | Agreement above chance |

## How it works

The network adds five ratios to the catalog measurements, takes log magnitudes and applies ten tanh units. Signed bytes hold the weights and scaling data. A positive score predicts confirmation. The model excludes IDs, dispositions, vetting scores and false-positive flags. It uses catalog fits and multiplicity, so this measures retrospective classification, not discovery from raw light curves.

## Reproduce

Run these commands from this folder in a Python 3.11 virtual environment. Leave assertions enabled.

```sh
python -m pip install numpy==2.4.6 scikit-learn==1.9.1
python verify.py
```

The verifier checks the saved export. [train_catalogs.py](train_catalogs.py) contains the training code.
