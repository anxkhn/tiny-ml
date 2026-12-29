# Source language identification

Identifies eight languages from file excerpts. The 610-byte model scored 99.5301% accuracy.

![Source language identification: worked example](./visual.png)

## Code

[code_lang_tiny.py](code_lang_tiny.py), 610 bytes.

```python
def predict(x):return max(zip('python c rust javascript sql html bash go'.split(),['4def |6import |1self.|1class |2None|3True|1python|1__', '5#include|1#define|2*/|1->|2void |1char |2NULL|2static ', '4fn |2::|1let |3#[|1impl |2mut |3pub |3!(', '1function|4var |2const |1=>|3===|4this.|1;\n|8require(|2document.|2export ', '2SELECT|3CREATE |1--|1 FROM |3;\n|1JOIN |1WHERE |2ALTER ', '1</|2<!|2<div|7<script|1="', '7bash|3${|2$(|1$1|2fi\n|3echo |1[[|2;;|1local |1#!/', '9package |4func |1:=|3import |4nil|1range |3go:|1chan |1defer |2map[']),key=lambda p:sum(int(t[0]) for t in p[1].split("|") if t[1:] in x))[0]
```

## Source data

The [archive list](corpus.py) pins GitHub release tags. Download the tarballs with `python corpus.py`. The loader reads up to 4,096 bytes per file, decodes UTF-8 and uses the extension as the label.

[django/django](https://codeload.github.com/django/django/tar.gz/refs/tags/5.1), [git/git](https://codeload.github.com/git/git/tar.gz/refs/tags/v2.46.0), [rust-lang/rust-clippy](https://codeload.github.com/rust-lang/rust-clippy/tar.gz/refs/tags/rust-1.81.0), [jquery/jquery](https://codeload.github.com/jquery/jquery/tar.gz/refs/tags/3.7.1), [postgres/postgres](https://codeload.github.com/postgres/postgres/tar.gz/refs/tags/REL_16_4), [jsdom/jsdom](https://codeload.github.com/jsdom/jsdom/tar.gz/refs/tags/v24.1.0), [golang/go](https://codeload.github.com/golang/go/tar.gz/refs/tags/go1.23.0), [twbs/bootstrap](https://codeload.github.com/twbs/bootstrap/tar.gz/refs/tags/v4.6.2), [Bash-it/bash-it](https://codeload.github.com/Bash-it/bash-it/tar.gz/refs/tags/v3.0.0), [bats-core/bats-core](https://codeload.github.com/bats-core/bats-core/tar.gz/refs/tags/v1.11.0), [BurntSushi/ripgrep](https://codeload.github.com/BurntSushi/ripgrep/tar.gz/refs/tags/14.1.0).

## Test data and split

Training: 10,359. Separate validation: 0. Test: 2,554. The loader filters long lines and binary files, then keeps the first copy of each whitespace-stripped excerpt. SHA-256 of the archive path modulo five assigns bucket zero to testing and the rest to training. A repository can contribute to both sets. Go files dominate the sample.

## Confusion matrix

Rows show the actual label. Columns show the prediction. The diagonal accounts for 2,542 of 2,554 examples.

| Actual | python | c | rust | javascript | sql | html | bash | go |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| python | 345 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| c | 0 | 352 | 0 | 1 | 2 | 0 | 0 | 0 |
| rust | 0 | 0 | 297 | 1 | 0 | 0 | 1 | 0 |
| javascript | 0 | 0 | 0 | 71 | 0 | 3 | 0 | 0 |
| sql | 0 | 0 | 1 | 0 | 101 | 0 | 0 | 0 |
| html | 0 | 0 | 0 | 0 | 0 | 40 | 0 | 0 |
| bash | 0 | 0 | 0 | 0 | 0 | 0 | 51 | 0 |
| go | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 1285 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 2,554 (2,542 correct, 12 errors) |
| Accuracy | 99.53% |
| Balanced accuracy (macro recall) | 99.15% |
| Macro precision | 97.83% |
| Macro F1 | 98.47% |
| Weighted F1 | 99.53% |
| Matthews correlation (MCC) | 0.9932 |
| Cohen's kappa | 0.9932 |

<details>
<summary>Per-class breakdown (8 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| python | 345 | 345 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| c | 355 | 352 | 1 | 3 | 99.72% | 99.15% | 99.95% | 99.44% |
| rust | 299 | 297 | 1 | 2 | 99.66% | 99.33% | 99.96% | 99.50% |
| javascript | 74 | 71 | 3 | 3 | 95.95% | 95.95% | 99.88% | 95.95% |
| sql | 102 | 101 | 2 | 1 | 98.06% | 99.02% | 99.92% | 98.54% |
| html | 40 | 40 | 3 | 0 | 93.02% | 100.00% | 99.88% | 96.39% |
| bash | 51 | 51 | 2 | 0 | 96.23% | 100.00% | 99.92% | 98.08% |
| go | 1,288 | 1,285 | 0 | 3 | 100.00% | 99.77% | 100.00% | 99.88% |

</details>

## How it works

A perceptron learns votes for short syntax fragments. Each fragment counts once per excerpt. A single digit stores its weight. The language with the largest sum wins, with ties going to the first label in the table.

## Reproduce

Run these commands from this folder in a Python 3.11 virtual environment. Leave assertions enabled.

```sh
python verify.py
```

The verifier checks the saved export. [train.py](train.py) contains the training code.
