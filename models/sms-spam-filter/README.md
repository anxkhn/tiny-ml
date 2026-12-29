# SMS spam filter

Flag spam with short groups of text patterns. The 346-byte file scored 98.45% accuracy, 93.94% spam F1.

![SMS spam filter: worked example](./visual.png)

## Code

`sms_spam_tiny.py` (346 bytes).

```python
import re
def spam(s):return bool(re.search(r'\d{5}|FREE|www|\.uk|FreeMsg|ringtone|[Tt]ones|[Mm]obile [Cc]',s)or any(sum(bool(re.search(p,s))for p in g.split('|'))>1 for g in r'\d{3}|[A-Z]{3}|\d/|[Tt]xt|[Oo]2|[Ss]ervice|[Ss]ms|[Cc]hance;\d{4}|[Cc]all;[A-Z]{4}|SMS;!|[Ss]ub;[Mm]obile|[Yy]our|\xa3|[Cc]ontent;\d{3}|[Ww]in;\d\d|[Ss]ex'.split(';')))
```

## Source data

The [UCI SMS Spam Collection](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip) stores a label and a message separated by a tab. `spam` accepts the message text and returns false for ham (0) or true for spam (1).

## Test data and split

The loader collapses exact message duplicates and checks that their labels agree. A stratified split with seed 42 assigns 4,136 unique messages to training and 1,035 to testing. No validation set is reserved. The verifier checks for repeated text across the combined split. Similar templates can still occur on both sides.

## Confusion matrix

Rows show the true class. Columns show the prediction. Each entry counts test examples.

1,019/1,035 correct (98.45%).

```text
        0    1
   0  895    9
   1    7  124
```

### Detailed classification metrics

Computed directly from the held-out confusion matrix above (positive class: **1**, negative class: **0**).

| Metric | Value | Definition |
| --- | ---: | --- |
| Test samples (N) | 1,035 | 1,019 correct, 16 errors (1.55% error rate) |
| True positives (TP) | 124 | Correctly predicted 1 |
| True negatives (TN) | 895 | Correctly predicted 0 |
| False positives (FP) | 9 | 0 predicted as 1 (FPR: 1.00%) |
| False negatives (FN) | 7 | 1 predicted as 0 (FNR: 5.34%) |
| Accuracy | 98.45% | (TP + TN) / N |
| Balanced accuracy | 96.83% | (Sensitivity + Specificity) / 2 |
| Precision (PPV) | 93.23% | TP / (TP + FP) |
| Recall / Sensitivity (TPR) | 94.66% | TP / (TP + FN) |
| Specificity (TNR) | 99.00% | TN / (TN + FP) |
| Negative predictive value (NPV) | 99.22% | TN / (TN + FN) |
| F1 score (1) | 93.94% | 2 * Precision * Recall / (Precision + Recall) |
| Macro F1 | 96.53% | Unweighted mean of class F1 scores |
| Matthews correlation (MCC) | 0.9306 | Balanced correlation (-1 to +1) |
| Cohen's kappa | 0.9305 | Agreement above chance |

## How it works

The first regular expression accepts a strong cue such as five consecutive digits or the word fragment `FREE`. If that fails, the code splits the remaining patterns into groups at semicolons. A group needs two distinct matching patterns. Repeating one pattern alone adds no extra vote.

The trainer rewards newly detected spam, charges more for a false alarm and accounts for pattern length. Only selected patterns and the voting rule go into the file.

## Reproduce

Run from the repository root with Python 3.11 in an active virtual environment. The verifier downloads missing data into `data/` at the repository root.

```sh
python -m pip install numpy scikit-learn
python models/sms-spam-filter/verify.py
```
