# Iris in one line

122 bytes, 120 train, 30 test, 30 correct, 100.00%.

![Iris in one line: worked example](./visual.png)

## Code

`iris_tiny.py` is 122 bytes without a trailing newline. `predict(x)` returns a zero-based index in this order: setosa, versicolor, virginica.

```python
predict=lambda x:(lambda a,b,c,d:(s:=[0,11.6-9*a-15.3*b+23.3*c+23*d,-23.2-12.4*a-18.7*b+31.2*c+38.7*d]).index(max(s)))(*x)
```

## Source data

UCI Iris. The scripts use the corrected copy bundled with scikit-learn (`load_iris`). [Source](https://archive.ics.uci.edu/dataset/53/iris)

## Test data and split

Keep all 150 flowers. The repeated measurement stays on one side of this split. The stratified 80/20 split (seed 42) gives 120 train and 30 test rows. Only training rows go into `fit`. The verifier checks that no input appears on both sides.

## Confusion matrix

Rows are the recorded labels. Columns are the predictions from `iris_tiny.py`.

| Actual / predicted | setosa | versicolor | virginica |
| --- | --- | --- | --- |
| setosa | 10 | 0 | 0 |
| versicolor | 0 | 10 | 0 |
| virginica | 0 | 0 | 10 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 30 (30 correct, 0 errors) |
| Accuracy | 100.00% |
| Balanced accuracy (macro recall) | 100.00% |
| Macro precision | 100.00% |
| Macro F1 | 100.00% |
| Weighted F1 | 100.00% |
| Matthews correlation (MCC) | 1.0000 |
| Cohen's kappa | 1.0000 |

<details>
<summary>Per-class breakdown (3 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| setosa | 10 | 10 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| versicolor | 10 | 10 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| virginica | 10 | 10 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |

</details>

## How it works

Pass sepal length, sepal width, petal length and petal width in centimeters as a list. Linear discriminant analysis fits a score for each species. Subtracting the setosa score from all three leaves two formulas. The highest score wins.

## Reproduce

From this folder, run the commands below. `verify.py` checks the shipped file against a fresh fit before scoring it. `train.py` rebuilds the file.

```sh
python -m pip install numpy==2.4.6 scikit-learn==1.9.1
python verify.py
python train.py
python verify.py
```
