# Key-value memory with attention

One attention head recalls the value paired with a query key. The 804 bytes of Python include all learned parameters. Verified result: 100.0000% accuracy.

![Key-value memory with attention: worked example](./visual.png)

## Code

[transformer_kv_tiny.py](transformer_kv_tiny.py), 804 bytes including the model parameters and inference code.

```python
import numpy as n,base64
w=n.frombuffer(base64.b85decode(b'=P2VzOWRo}yh{t?)u<ge|HL)6HBhzuH?-N}(aEg6<_E_Sn*FCN!Z{I4LpM3e`q)aq;h^hM@X<skG7d_MAD*HO_fXkM%3D3FtMBs@S-s#^T@VxPBqvb(?U^mixw?2r<;%g}I4t_yRqs~ItvBSe`C`iV-Tufg4W_F@54*SgGEoO46jMsPyOG|?t^OiI%O|67+Sy>5LF4+Vr@}!H#59ww4W3U}iXm3Os0dWI;PcPoLP5jA0o$eS>b}M3Geztx8AwvXtCr)(q5L2!)g`l7-{)h%Q3VgMrRzBc!UCbQ@t#ponI}%jqa#(s;oi>UQcBXR{KKEkz=-NmI`S~j^#0hv3AO}iElB{$3%_wLS;jv(&>RNK1<lS*G&4Vz!B8qJZ@iY;=d#GmM#4ZLy*DjDv^v4-NC}sY(<)&AW8SdfDX_OcH&qG68Va*Ku|GG)69e!o-?~>B@tHjFy;tMA7AD9R9@N#<u|a01OVPP9{QT;~%SpB&My5N)8PFBS3&OfYLfcmMu`)`z^<Uuitu7zePzc)X%grwn=F$mR`<jwZ!|+E$8eq7}Jm3MKC&xfB'),"b")*0.012
e,u,Q,K,V,O,H=w.reshape(7,8,8)
def f(x):
 k,v=n.array(x[:-1]).reshape(-1,2).T
 s=e[x[-1]]@Q@(e[k]@K).T/8**.5
 a=n.exp(s-s.max())
 return (a/a.sum()@(u[v]@V)@O@H).argmax()
```

## Source data

[tasks.py](tasks.py) generates integer key-value pairs followed by one query. Keys and values each range from 0 to 7. No download is required.

## Test data and split

Training draws 307,200 examples with 2 to 5 pairs. There is no validation split. Training uses offsets (value minus key modulo 8) from 0 to 5. Testing reserves offsets 6 and 7 and keeps 2,000 distinct examples for each length from 5 through 8.

## Confusion matrix

The model answered all 2,000 queries correctly at each length.

Rows show actual classes. Columns show predictions. Correct: 8,000 of 8,000.

| Actual / predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1004 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 1003 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 997 | 0 | 0 | 0 | 0 | 0 |
| 3 | 0 | 0 | 0 | 1019 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 | 987 | 0 | 0 | 0 |
| 5 | 0 | 0 | 0 | 0 | 0 | 1028 | 0 | 0 |
| 6 | 0 | 0 | 0 | 0 | 0 | 0 | 980 | 0 |
| 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 982 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 8,000 (8,000 correct, 0 errors) |
| Accuracy | 100.00% |
| Balanced accuracy (macro recall) | 100.00% |
| Macro precision | 100.00% |
| Macro F1 | 100.00% |
| Weighted F1 | 100.00% |
| Matthews correlation (MCC) | 1.0000 |
| Cohen's kappa | 1.0000 |

<details>
<summary>Per-class breakdown (8 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,004 | 1,004 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 1 | 1,003 | 1,003 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 2 | 997 | 997 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 3 | 1,019 | 1,019 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 4 | 987 | 987 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 5 | 1,028 | 1,028 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 6 | 980 | 980 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| 7 | 982 | 982 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |

</details>

## How it works

One attention head compares the query with all keys. A softmax gives each value a weight, and a linear readout selects the answer. Seven small matrices share a single scale for their signed byte weights.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy
python verify.py
```
