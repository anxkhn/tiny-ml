# Star, galaxy or quasar?

198 bytes, 8000 train, 2000 test, 1961 correct, 98.05%.

![Star, galaxy or quasar?: worked example](./visual.png)

## Code

`sdss_tiny.py` is 198 bytes without a trailing newline. `predict(x)` returns a zero-based index in this order: GALAXY, QSO, STAR.

```python
predict=lambda x:((0 if x[3]<=13.931 else 2) if x[5]<=0.0030147 else ((0 if x[4]<=17.806 else ((0 if x[5]<=0.21359 else 1) if x[0]<=20.858 else 0)) if x[5]<=0.54071 else (1 if x[1]<=21.438 else 0)))
```

## Source data

Sloan Digital Sky Survey DR17. This query joins PhotoObj magnitudes to SpecObj spectra and takes the first 10,000 matches by spectrum ID. This slice favors galaxies. [Source](https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch?cmd=select+top+10000+p.u%2Cp.g%2Cp.r%2Cp.i%2Cp.z%2Cs.z+as+redshift%2Cs.class+from+SpecObj+s+join+PhotoObj+p+on+s.bestObjID%3Dp.objID+where+s.class+in+%28%27STAR%27%2C%27GALAXY%27%2C%27QSO%27%29+order+by+s.specObjID&format=csv)

## Test data and split

Keep the first row for each distinct set of six measurements. The stratified 80/20 split (seed 42) gives 8000 train and 2000 test rows. Only training rows go into `fit`. The verifier checks that no input appears on both sides.

## Confusion matrix

Rows are the recorded labels. Columns are the predictions from `sdss_tiny.py`.

| Actual / predicted | GALAXY | QSO | STAR |
| --- | --- | --- | --- |
| GALAXY | 1681 | 5 | 1 |
| QSO | 33 | 100 | 0 |
| STAR | 0 | 0 | 180 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 2,000 (1,961 correct, 39 errors) |
| Accuracy | 98.05% |
| Balanced accuracy (macro recall) | 91.61% |
| Macro precision | 97.59% |
| Macro F1 | 94.20% |
| Weighted F1 | 97.95% |
| Matthews correlation (MCC) | 0.9280 |
| Cohen's kappa | 0.9265 |

<details>
<summary>Per-class breakdown (3 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GALAXY | 1,687 | 1,681 | 33 | 6 | 98.07% | 99.64% | 89.46% | 98.85% |
| QSO | 133 | 100 | 5 | 33 | 95.24% | 75.19% | 99.73% | 84.03% |
| STAR | 180 | 180 | 1 | 0 | 99.45% | 100.00% | 99.95% | 99.72% |

</details>

## How it works

Pass `[u, g, r, i, z, redshift]`. The last value comes from a spectrum, so this model cannot classify an image alone. The tree separates stars near zero redshift and uses brightness to sort out some ambiguous cases. Each branch becomes a Python comparison.

## Reproduce

From this folder, run the commands below. `verify.py` checks the shipped file against a fresh fit before scoring it. `train.py` rebuilds the file. The first run uses `curl` to cache the download in the sibling `tiny-classifiers/data` directory.

```sh
python -m pip install numpy==2.4.6 scikit-learn==1.9.1
python verify.py
python train.py
python verify.py
```
