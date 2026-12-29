# Which wine cultivar?

206 bytes, 142 train, 36 test, 35 correct, 97.22%.

![Which wine cultivar?: worked example](./visual.png)

## Code

`wine_tiny.py` is 206 bytes without a trailing newline. `predict(x)` returns a zero-based index in this order: class_0, class_1, class_2.

```python
predict=lambda x:(s:=[0]+[sum(a*b for a,b in zip(w,[1]+x)) for w in [[2061,-99,-31,-237,19,-0.613,-13,-27,92,21,-28,123,-60,-0.322],[819,-36,8,-21,18,0.223,-42,-85,45,-54,14,-173,-92,-0.14]]]).index(max(s))
```

## Source data

UCI Wine. The scripts use the copy bundled with scikit-learn (`load_wine`). [Source](https://archive.ics.uci.edu/dataset/109/wine)

## Test data and split

Use all 178 wines in their original order before splitting. The stratified 80/20 split (seed 42) gives 142 train and 36 test rows. Only training rows go into `fit`. The verifier checks that no input appears on both sides.

An earlier discriminant model missed two wines on this split. I switched to logistic regression after seeing that result. The score below uses the same test rows, so it is not an independent estimate after model selection.

## Confusion matrix

Rows are the recorded labels. Columns are the predictions from `wine_tiny.py`.

| Actual / predicted | class_0 | class_1 | class_2 |
| --- | --- | --- | --- |
| class_0 | 12 | 0 | 0 |
| class_1 | 0 | 14 | 0 |
| class_2 | 0 | 1 | 9 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 36 (35 correct, 1 errors) |
| Accuracy | 97.22% |
| Balanced accuracy (macro recall) | 96.67% |
| Macro precision | 97.78% |
| Macro F1 | 97.10% |
| Weighted F1 | 97.20% |
| Matthews correlation (MCC) | 0.9589 |
| Cohen's kappa | 0.9577 |

<details>
<summary>Per-class breakdown (3 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| class_0 | 12 | 12 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| class_1 | 14 | 14 | 1 | 0 | 93.33% | 100.00% | 95.45% | 96.55% |
| class_2 | 10 | 9 | 0 | 1 | 100.00% | 90.00% | 100.00% | 94.74% |

</details>

## How it works

Pass the 13 chemistry values in `load_wine` order as a list. Logistic regression combines the tests into cultivar scores. Subtracting the first score gives a zero baseline and saves one row of coefficients. The model keeps decimals for magnesium and proline because their larger values amplify rounding errors.

## Reproduce

From this folder, run the commands below. `verify.py` checks the shipped file against a fresh fit before scoring it. `train.py` rebuilds the file.

```sh
python -m pip install numpy==2.4.6 scikit-learn==1.9.1
python verify.py
python train.py
python verify.py
```
