# Source language identification

Identifies eight languages from file excerpts. The 610-byte model scored 99.5301% accuracy.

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

## How it works

A perceptron learns votes for short syntax fragments. Each fragment counts once per excerpt. A single digit stores its weight. The language with the largest sum wins, with ties going to the first label in the table.

## Reproduce

Run these commands from this folder in a Python 3.11 virtual environment. Leave assertions enabled.

```sh
python verify.py
```

The verifier checks the saved export. [train.py](train.py) contains the training code.
