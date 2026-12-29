# Language identification in Latin script

Identify ten languages by counting character pairs. Test accuracy for the 682-byte file: Full passages: 97.64%; First 100 characters: 91.38%.

![Language identification in Latin script: worked example](./visual.png)

## Code

`langid_tiny.py` (682 bytes).

```python
import re
def lang(s):
 s=''.join(c if c.isascii()else chr(65+ord(c)%26)for c in s.lower())
 return max(range(10),key=lambda i:sum(min(2,s.count(g))for g in re.findall('..','thf why edbyg eafogho wawnt bulyshclascurphexptm|iJ yo JnueJ l Day HoadRnn mRosaHieZscudorDunrRRs|TodoXTm ouo aXZ ei onh qumadLe clhgtemRrfa ZpeAn|Q ourZt tZquZele QZ u ZsieP nsmZeu c FZtuiZpauts|eihrzuausch ehunwuieufwehlsthtimfSbeiq uZotzheah|ttY o zi Ylli uodizzccaloBnngiglcotQscnz uBlazne|eeaaijoo voegeuiop zvaj weieux hjkdox t jnzip ou|Ur Ui v Mrt ocskavttm VrfMomVnadh igvUpVr V mVkt|czw owrz znizyi V dz wwyzey ieejaKa szycodz Jwo |T Tnyak i dTir ysTlelTnTndTrbitTedu yeveNtekn aN'.split('|')[i])))
```

## Source data

[WiLI-2018](https://zenodo.org/records/841984/files/wili-2018.zip) pairs Wikipedia passages with language codes. The selected labels, in order, are English, Spanish, Portuguese, French, German, Italian, Dutch, Swedish, Polish and Turkish.

## Test data and split

Each official split starts with 500 passages per language. The loader removes 41 training passages whose first 100 characters match a test prefix after lowercasing. It uses test text only for this exclusion. The first fit uses 4,000 passages and validates on 959. The final fit uses all 4,959 retained passages and tests on 5,000. The short test truncates those same passages.

## Confusion matrix

Rows show the true class. Columns show the prediction. Each entry counts test examples.

Full passages: 4,882/5,000 correct (97.64%).

```text
        0    1    2    3    4    5    6    7    8    9
   0  492    1    1    0    3    0    0    0    1    2
   1    5  486    1    1    2    5    0    0    0    0
   2   15    4  467    2    6    2    1    1    0    2
   3    4    2    0  493    0    0    0    0    0    1
   4    3    3    1    3  484    3    1    1    1    0
   5    6    1    2    1    2  482    0    0    2    4
   6    3    0    0    4    4    0  488    0    1    0
   7    0    0    0    0    1    0    0  498    0    1
   8    2    0    0    0    2    0    0    0  496    0
   9    3    1    0    0    0    0    0    0    0  496
```

First 100 characters: 4,569/5,000 correct (91.38%).

```text
        0    1    2    3    4    5    6    7    8    9
   0  444    5    3    3    9   11    3    5    5   12
   1    5  468    6    4    4    8    0    0    5    0
   2   12   32  431    1    5    8    2    1    1    7
   3    2   10    6  460    3    9    0    2    1    7
   4    8    8    8   12  436    5    5    9    4    5
   5    9   25   10    3    3  440    0    0    5    5
   6   12    5    0    7   13    1  455    1    2    4
   7    0    2    1    1    2    6    4  476    0    8
   8    2    0    0    0    3    1    0    0  494    0
   9    6   11    2    2    0    5    0    1    8  465
```

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 5,000 (4,882 correct, 118 errors) |
| Accuracy | 97.64% |
| Balanced accuracy (macro recall) | 97.64% |
| Macro precision | 97.69% |
| Macro F1 | 97.64% |
| Weighted F1 | 97.64% |
| Matthews correlation (MCC) | 0.9738 |
| Cohen's kappa | 0.9738 |

<details>
<summary>Per-class breakdown (10 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 500 | 492 | 41 | 8 | 92.31% | 98.40% | 99.09% | 95.26% |
| 1 | 500 | 486 | 12 | 14 | 97.59% | 97.20% | 99.73% | 97.39% |
| 2 | 500 | 467 | 5 | 33 | 98.94% | 93.40% | 99.89% | 96.09% |
| 3 | 500 | 493 | 11 | 7 | 97.82% | 98.60% | 99.76% | 98.21% |
| 4 | 500 | 484 | 20 | 16 | 96.03% | 96.80% | 99.56% | 96.41% |
| 5 | 500 | 482 | 10 | 18 | 97.97% | 96.40% | 99.78% | 97.18% |
| 6 | 500 | 488 | 2 | 12 | 99.59% | 97.60% | 99.96% | 98.59% |
| 7 | 500 | 498 | 2 | 2 | 99.60% | 99.60% | 99.96% | 99.60% |
| 8 | 500 | 496 | 5 | 4 | 99.00% | 99.20% | 99.89% | 99.10% |
| 9 | 500 | 496 | 10 | 4 | 98.02% | 99.20% | 99.78% | 98.61% |

</details>

## How it works

`lang` lowercases the passage and maps each non-ASCII character to an uppercase letter using its code point modulo 26. This keeps some accent information in a single ASCII character. The string holds 24 character pairs per language, separated into groups by vertical bars.

`findall` reads each group two characters at a time. Each pair contributes at most two votes, so repeated words have limited influence. `max` picks the language with the most votes. Training chooses pairs that separate competing languages, so the file needs no individual numeric weights.

## Reproduce

Run from the repository root with Python 3.11 in an active virtual environment. The verifier downloads missing data into `data/` at the repository root.

```sh
python -m pip install numpy
python models/latin-language-detector/verify.py
```
