# Which mushrooms did UCI label poisonous?

149 bytes, 6499 train, 1625 test, 1625 correct, 100.00%.

![Which mushrooms did UCI label poisonous?: worked example](./visual.png)

## Code

`mushroom_tiny.py` is 149 bytes without a trailing newline. `predict(x)` returns a zero-based index in this order: edible, poisonous.

```python
predict=lambda x:int(x[4] not in "aln" or x[19]=="r" or x[14]=="y" or x[1]=="g" or x[0]=="c" or x[7]=="n" and x[12]=="y" or x[7]=="n" and x[20]=="c")
```

## Source data

UCI Mushroom. Each row describes a hypothetical mushroom using 22 categorical fields. Keep the question mark for missing stalk roots. [Source](https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data)

## Test data and split

Keep the first row for each distinct feature vector. Never pass the first column (the answer) to the classifier. The stratified 80/20 split (seed 42) gives 6499 train and 1625 test rows. Only training rows go into `fit`. The verifier checks that no input appears on both sides.

## Confusion matrix

Rows are the recorded labels. Columns are the predictions from `mushroom_tiny.py`.

| Actual / predicted | edible | poisonous |
| --- | --- | --- |
| edible | 842 | 0 |
| poisonous | 0 | 783 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above (positive class: **poisonous**, negative class: **edible**).

| Metric | Value | Definition |
| --- | ---: | --- |
| Test samples (N) | 1,625 | 1,625 correct, 0 errors (0.00% error rate) |
| True positives (TP) | 783 | Correctly predicted poisonous |
| True negatives (TN) | 842 | Correctly predicted edible |
| False positives (FP) | 0 | edible predicted as poisonous (FPR: 0.00%) |
| False negatives (FN) | 0 | poisonous predicted as edible (FNR: 0.00%) |
| Accuracy | 100.00% | (TP + TN) / N |
| Balanced accuracy | 100.00% | (Sensitivity + Specificity) / 2 |
| Precision (PPV) | 100.00% | TP / (TP + FP) |
| Recall / Sensitivity (TPR) | 100.00% | TP / (TP + FN) |
| Specificity (TNR) | 100.00% | TN / (TN + FP) |
| Negative predictive value (NPV) | 100.00% | TN / (TN + FN) |
| F1 score (poisonous) | 100.00% | 2 * Precision * Recall / (Precision + Recall) |
| Macro F1 | 100.00% | Unweighted mean of class F1 scores |
| Matthews correlation (MCC) | 1.0000 | Balanced correlation (-1 to +1) |
| Cohen's kappa | 1.0000 | Agreement above chance |

## How it works

Pass the 22 single-letter codes in UCI order. Training finds odor codes seen only in poisonous examples, then adds tests for other traits and pairs of traits that cover the remaining cases. **Never use this to decide whether to eat a mushroom.** The records cover a limited set of descriptions and species.

## Reproduce

From this folder, run the commands below. `verify.py` checks the shipped file against a fresh fit before scoring it. `train.py` rebuilds the file. The first run uses `curl` to cache the download in the sibling `tiny-classifiers/data` directory.

```sh
python -m pip install numpy==2.4.6 scikit-learn==1.9.1
python verify.py
python train.py
python verify.py
```
