# SMS spam filter

Flag spam with short groups of text patterns. The 346-byte file scored 98.45% accuracy, 93.94% spam F1.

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

## How it works

The first regular expression accepts a strong cue such as five consecutive digits or the word fragment `FREE`. If that fails, the code splits the remaining patterns into groups at semicolons. A group needs two distinct matching patterns. Repeating one pattern alone adds no extra vote.

The trainer rewards newly detected spam, charges more for a false alarm and accounts for pattern length. Only selected patterns and the voting rule go into the file.

## Reproduce

Run from the repository root with Python 3.11 in an active virtual environment. The verifier downloads missing data into `data/` at the repository root.

```sh
python -m pip install numpy scikit-learn
python models/sms-spam-filter/verify.py
```
