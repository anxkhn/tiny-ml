# Three penguin species

147 bytes, 266 train, 67 test, 67 correct, 100.00%.

## Code

`penguins_tiny.py` is 147 bytes without a trailing newline. `predict(x)` returns a zero-based index in this order: Adelie, Chinstrap, Gentoo.

```python
predict=lambda x:(lambda a,b,c,d:(s:=[0,-16.55+1.673*a-1.532*b-0.06504*c-0.004364*d,-30.1+0.9896*a-2.884*b+0.1472*c+0.001303*d]).index(max(s)))(*x)
```

## Source data

Palmer Penguins, collected by Kristen Gorman and the Palmer Station team. This copy comes from the seaborn data repository. [Source](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv)

## Test data and split

Keep the 333 rows with every field present. Omit island and sex from the inputs. The stratified 80/20 split (seed 42) gives 266 train and 67 test rows. Only training rows go into `fit`. The verifier checks that no input appears on both sides.

## Confusion matrix

Rows are the recorded labels. Columns are the predictions from `penguins_tiny.py`.

| Actual / predicted | Adelie | Chinstrap | Gentoo |
| --- | --- | --- | --- |
| Adelie | 29 | 0 | 0 |
| Chinstrap | 0 | 14 | 0 |
| Gentoo | 0 | 0 | 24 |

## How it works

Pass a list with bill length, bill depth and flipper length in millimeters, then mass in grams. Logistic regression combines those measurements. A long bill helps distinguish Chinstrap from Adelie. The code folds the training averages and scales into two scores relative to Adelie.

## Reproduce

From this folder, run the commands below. `verify.py` checks the shipped file against a fresh fit before scoring it. `train.py` rebuilds the file. The first run uses `curl` to cache the download in the sibling `tiny-classifiers/data` directory.

```sh
python -m pip install numpy==2.4.6 scikit-learn==1.9.1
python verify.py
python train.py
python verify.py
```
