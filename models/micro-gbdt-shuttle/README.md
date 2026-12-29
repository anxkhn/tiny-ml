# Shuttle gradient boosting classifier

Distinguishes Rad Flow from other shuttle states. The **758-byte** model achieved **99.903448% accuracy**.

## Code

[`gbdt_tiny.py`](gbdt_tiny.py) contains 758 bytes including line breaks.

```python
def predict(x):return int((((200 if x[8]<=1 else -188) if x[1]<=-27 else (200 if x[1]<=5 else -43)) if x[0]<=54 else ((-200 if x[7]<=-166 else 200) if x[8]<=3 else -200))+(((137 if x[8]<=1 else -122) if x[1]<=-25 else (136 if x[8]<=63 else -186)) if x[0]<=54 else ((-137 if x[7]<=-166 else 137) if x[8]<=3 else -137))+(((119 if x[7]<=36 else -452) if x[6]<=23 else (-47 if x[1]<=-30 else 118)) if x[0]<=54 else ((119 if x[4]<=252 else -119) if x[8]<=3 else -119))+(((-13 if x[1]<=-11 else 110) if x[1]<=7 else (135 if x[8]<=3 else -224)) if x[0]<=54 else ((110 if x[4]<=252 else -110) if x[8]<=3 else -110))+(((106 if x[7]<=36 else -227) if x[6]<=24 else (104 if x[1]<=19 else -107)) if x[0]<=54 else ((-106 if x[7]<=-166 else 106) if x[8]<=3 else -106))>0)
```

## Source data

[UCI Statlog Shuttle](https://archive.ics.uci.edu/static/public/148/statlog+shuttle.zip) contains NASA telemetry in whitespace-separated rows. Nine integer features precede the state label. State 1 is Rad Flow. The other six states form the negative class.

## Test data and split

Training uses all 43,500 official training rows with no additional validation split. Testing uses the separate 14,500 rows in `shuttle.tst`. The published split mixes time periods. It does not measure forecasting performance.

## Confusion matrix

Rows give the true class. Columns give the prediction.

| Actual / predicted | Other | Rad Flow |
| --- | --- | --- |
| Other | 3011 | 11 |
| Rad Flow | 3 | 11475 |

Correct: 14,486 of 14,500.

## How it works

Five depth-three trees add their leaf scores. The exporter rounds each score to hundredths and writes integer comparisons directly into Python. The common positive learning rate leaves the sign unchanged, so the model only needs to check whether the sum exceeds zero.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model. The verifier uses `gzip` to read the training archive. Skip the download if you already have the files in the paths below.

```sh
python -m pip install numpy scikit-learn
mkdir -p data
curl -fL 'https://archive.ics.uci.edu/static/public/148/statlog+shuttle.zip' -o data/shuttle.zip
python verify.py
```

Compare the output with [the recorded run](results.txt).
