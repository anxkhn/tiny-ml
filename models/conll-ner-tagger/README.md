# CoNLL English entity tagger

Tags people, organizations, places and other named entities. The **1494-byte** model achieved **92.563799% token accuracy**.

![CoNLL English entity tagger: worked example](./visual.png)

## Code

[`ner_tagger_tiny.py`](ner_tagger_tiny.py) contains 1494 bytes including line breaks.

```python
import numpy as n,zlib,base64
b=base64.b85decode
D=zlib.decompress(b('c-qZb*^<N{2#nR;|NqPTu(MM+L_sjMd73h#TulS!I8G0atq)f=DR3&yeNWLa4Q|E`PIYNBSE{4K-1$h!9B-6EA}><xIKnX1r59!SN{47FR`IB#sS4l=Uk+e~Z`GzD46X3@;}UFOh`F0l^d|ALO;?=oc>5{hNX}o&+QxS@zA+1Lr?DWIPgxor2E!QM?S$dyhtBMym62#+;yw0##A(=O|M0k7M?U&V9Ko9cR5_GeZ)rDa4CqiB#OY+HygS+}oF_XBo0~@z9*8~Qc<B&s*Cx&g$T$`3BTXr9v}wiIm%(SG_2~(@5vjR*&B!`Fe$!Wrukx+XS<DPc=q{DOUY@$sh6IQV=_r^)%^+iyGSIb6)Fx6z<h{;IF#0o(!R)#;KHMm6pM4nf6yJvZ(`y429L=0>9iA>83*Ij;2HaGl5m6j&2hg0r{zI4KI!keIDk-11;1kXf0zsyL>%a6P9lkLU!@G*MREO!yc*9)QLa$lEio0o8VB6Y*#!Zi)QXZ0kn@l*k6$%7IsStG+o?RB#6dZh`c<7y-X|<dkCAU>fwRv1<EMaX?5m$U-MOXH)^g4t7oR;HQEzm$zXC?956M+~7&@Z}`G%x-yO<bmA^RpR}EgKmIgDNW+>oA!w-tq<DGq-oDJ35ofbCO+G^jG9%{}1YI1g!'))
w=n.frombuffer(b('cUFg&nYf3zhFMo+n~H_jWmp%;h-iqJ=UJP0d6|gIhn$<1Z&*m~cxQ}xXs3wV6<CM4h-Zq4-HBP~xvPnX&w5Fjd2@M*tk-s!nuv$EnT2C`q<Oe#nV6S+n1_p)dVHF9$(bvchlZzVXvRy7hFOT2=y{uniB;N#d6|W$h-rF$cA1ulNKEEuiI}K|h<BI8ys>x`j9hYujB`3gv{?'),'B').astype(int)
w=n.stack([w//16,w%16],1).flatten()-8
def f(w):
 c=D[zlib.crc32(w.lower().encode())%len(D)]
 return [w.istitle(),w.isupper(),w[:1].isupper(),w.isalpha(),w.isdigit(),len(w)>3,'-'in w,w.endswith(('an','ish','ese','ian')),w in('in','at','from','to','of'),w in('said','says','told'),not w]+[c==i for i in range(1,6)]
def X(s):
 a=list(map(f,['']+s+['']))
 return [a[i]+a[i+1]+a[i+2]+[1]for i in range(len(s))]
def predict(s):return (n.maximum(0,X(s)@w[:-30].reshape(6,49).T)@w[-30:].reshape(5,6).T).argmax(1).tolist()if s else []
```

## Source data

[CoNLL-2003 English](https://github.com/synalp/NER/tree/master/corpus/CoNLL-2003) contains Reuters news text. Each row lists a token, part of speech, chunk and entity tag. Blank lines separate sentences.

## Test data and split

The lexicon and network use `train` (14,041 sentences, 203,621 tokens). `testa` selects the export (3,250 sentences, 51,362 tokens). `testb` supplies the final 3,453 sentences and 46,435 tokens. The loader drops document markers and merges B and I prefixes. It keeps the published splits without deduplication.

## Confusion matrix

Rows give the true class. Columns give the prediction.

| Actual / predicted | O | PER | ORG | LOC | MISC |
| --- | --- | --- | --- | --- | --- |
| O | 37675 | 307 | 139 | 78 | 124 |
| PER | 197 | 2209 | 184 | 88 | 95 |
| ORG | 315 | 611 | 1187 | 217 | 166 |
| LOC | 155 | 193 | 172 | 1310 | 95 |
| MISC | 130 | 121 | 35 | 31 | 601 |

Correct: 42,982 of 46,435. Entity-only token F1 66.027994%.

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 46,435 (42,982 correct, 3,453 errors) |
| Accuracy | 92.56% |
| Balanced accuracy (macro recall) | 71.81% |
| Macro precision | 72.57% |
| Macro F1 | 71.50% |
| Weighted F1 | 92.42% |
| Matthews correlation (MCC) | 0.7591 |
| Cohen's kappa | 0.7584 |

<details>
<summary>Per-class breakdown (5 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O | 38,323 | 37,675 | 797 | 648 | 97.93% | 98.31% | 90.18% | 98.12% |
| PER | 2,773 | 2,209 | 1,232 | 564 | 64.20% | 79.66% | 97.18% | 71.10% |
| ORG | 2,496 | 1,187 | 530 | 1,309 | 69.13% | 47.56% | 98.79% | 56.35% |
| LOC | 1,925 | 1,310 | 414 | 615 | 75.99% | 68.05% | 99.07% | 71.80% |
| MISC | 918 | 601 | 480 | 317 | 55.60% | 65.47% | 98.95% | 60.13% |

</details>

## How it works

A hashed dictionary stores common exceptions to capitalization rules. Six hidden units combine dictionary hits, spelling and case for a token and its two neighbors. Each weight takes four bits. The score counts tokens, so a correct tag can earn credit even when the full entity span is wrong.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model. The loader downloads missing data to `../../data`.

```sh
python -m pip install numpy
python verify.py
```

Compare the output with [the recorded run](results.txt).
