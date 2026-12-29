# ECG anomaly autoencoder

Flags beats that reconstruct poorly. The **750-byte** model achieved **0.98646037 AUROC**.

![ECG anomaly autoencoder: worked example](./visual.png)

## Code

[`anomaly_ecg_tiny.py`](anomaly_ecg_tiny.py) contains 750 bytes including line breaks.

```python
import numpy as n,base64
w=n.frombuffer(base64.b85decode(b'2}NmteQHWIC>06_2nYuU2M7oW2?`1e3=Iws5D^j-6%`g178Vs05)cjx2?hiM0RRC1|Nj2|{r&y?{QLU)`S|zt_4M-b@bK^N@9*#L@bK~R^78ZZ^z`)f^z-uX?CIp++SJg^&Cb!)+TrQ(`ThX}1_uWS2nYxW2nPlO{qg4E-rnNs?d|IiO=LqW4fyl&>hAUO@$v8P?(FUC?Ca|4>FDU@=H=t!;o#rj-`?Hc-rwNj<mTw=?C$XK^7Qrh`1<?%{Qds_009F60|W#F1Ox;G0|NpA0s;a80s{jA0|Np90R8#%@a^Z~-{0lz^!^JPBr7j5Fe@Y*6cG>*5fT#<6B7{&|MBnp5hgoPQbsy!kE7)kJ4h`J2lU$6+S=ON+S=OO-{9fn<mc$=?C<jQ_xSw%{{R320s;X5{`>g$_4V}g^YZfY^7Hfa^Y!!d^Yrxe^z`%d^!4`m_xSnx`~3d@|NjF82M7rZ4G<F+85<lO85I!<1_1W$>+J9G_x=eMASWp-EiN%MHa9suKtn(>8xaQm{}2@l'),'b').reshape(3,140)/338
def score(x):
 z=n.clip(w@x,[-11.51, -3.94, -3.42],[-8.97, 4.42, 2.21])
 return ((x-z@w)**2).sum()
def predict(x):return score(x)>45.63592
```

## Source data

[ECG5000](https://www.timeseriesclassification.com/aeon-toolkit/ECG5000.zip) comes from the UCR time series archive. Each whitespace-delimited row contains a beat label and 140 samples. Class 1 means normal. Classes 2 through 5 count as anomalies.

## Test data and split

Of 500 official training rows, the loader keeps only the 292 normal beats. It fits the basis, clipping bounds and 95th-percentile error threshold on those beats alone. There is no validation set. All 4,500 official test beats enter scoring. This is a beat-level benchmark, with no patient holdout guarantee.

## Confusion matrix

Rows give the true class. Columns give the prediction.

| Actual / predicted | Normal | Anomaly |
| --- | --- | --- |
| Normal | 2508 | 119 |
| Anomaly | 39 | 1834 |

Correct: 4,342 of 4,500. Anomaly F1: 0.95870361. AUROC uses the continuous error before thresholding.

### Detailed classification metrics

Computed directly from the held-out confusion matrix above (positive class: **Anomaly**, negative class: **Normal**).

| Metric | Value | Definition |
| --- | ---: | --- |
| Test samples (N) | 4,500 | 4,342 correct, 158 errors (3.51% error rate) |
| True positives (TP) | 1,834 | Correctly predicted Anomaly |
| True negatives (TN) | 2,508 | Correctly predicted Normal |
| False positives (FP) | 119 | Normal predicted as Anomaly (FPR: 4.53%) |
| False negatives (FN) | 39 | Anomaly predicted as Normal (FNR: 2.08%) |
| Accuracy | 96.49% | (TP + TN) / N |
| Balanced accuracy | 96.69% | (Sensitivity + Specificity) / 2 |
| Precision (PPV) | 93.91% | TP / (TP + FP) |
| Recall / Sensitivity (TPR) | 97.92% | TP / (TP + FN) |
| Specificity (TNR) | 95.47% | TN / (TN + FP) |
| Negative predictive value (NPV) | 98.47% | TN / (TN + FN) |
| F1 score (Anomaly) | 95.87% | 2 * Precision * Recall / (Precision + Recall) |
| Macro F1 | 96.41% | Unweighted mean of class F1 scores |
| Matthews correlation (MCC) | 0.9288 | Balanced correlation (-1 to +1) |
| Cohen's kappa | 0.9282 | Agreement above chance |

## How it works

Three principal directions encode a heartbeat. The model clips each coordinate to its training range between the 10th and 90th percentiles, then uses the same quantized directions to rebuild the beat. Squared reconstruction error supplies the anomaly score.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model. The loader downloads missing data to `../../data`.

```sh
python -m pip install numpy scikit-learn
python verify.py
```

Compare the output with [the recorded run](results.txt).
