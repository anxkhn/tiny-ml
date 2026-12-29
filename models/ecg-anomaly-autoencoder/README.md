# ECG anomaly autoencoder

Flags beats that reconstruct poorly. The **750-byte** model achieved **0.98646037 AUROC**.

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

## How it works

Three principal directions encode a heartbeat. The model clips each coordinate to its training range between the 10th and 90th percentiles, then uses the same quantized directions to rebuild the beat. Squared reconstruction error supplies the anomaly score.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model. The loader downloads missing data to `../../data`.

```sh
python -m pip install numpy scikit-learn
python verify.py
```

Compare the output with [the recorded run](results.txt).
