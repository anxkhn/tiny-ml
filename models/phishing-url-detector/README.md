# Phishing URL classification

Tests a two-condition rule on PhiUSIIL. The 86-byte model scored 99.7676% accuracy.

## Code

[phishing_url_tiny.py](phishing_url_tiny.py), 86 bytes.

```python
def predict(url):return int(not(url.count('/')==2 and url.startswith('https://www.')))
```

## Source data

The [UCI PhiUSIIL download](https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip) contains a zipped CSV. The loader reads only the URL and label, reversing the label so phishing is positive.

## Test data and split

Training: 192,080. Separate validation: 0. Test: 42,608. The loader keeps valid HTTP and HTTPS hosts, normalizes host names, default ports and empty paths, drops fragments for comparison and keeps the first matching URL. It hashes the registrable domain modulo five. Bucket zero goes to testing. Unknown suffixes use the last two host labels. No domain group crosses the split.

## Confusion matrix

Rows show the actual label. Columns show the prediction. The diagonal accounts for 42,509 of 42,608 examples.

| Actual | Legitimate | Phishing |
| --- | --- | --- |
| Legitimate | 26981 | 0 |
| Phishing | 99 | 15528 |

F1 for the positive class (phishing): 99.6822%.

## How it works

Training searches short combinations of formatting tests. The winning rule accepts only strings starting with `https://www.` that contain exactly two slashes. PhiUSIIL formats many legitimate URLs this way. A normal page with a path triggers an alarm. This benchmark measures formatting bias and cannot justify blocking traffic.

## Reproduce

Run these commands from this folder in a Python 3.11 virtual environment. Leave assertions enabled.

```sh
python -m pip install tldextract==5.4.0
python verify.py
```

The verifier checks the saved export. [train.py](train.py) contains the training code.
