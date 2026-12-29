# PubMed citation classification

The graph model predicts a paper category from its words and citations. The 967 bytes of Python include all learned parameters. Verified result: 80.9000% accuracy.

![PubMed citation classification: worked example](./visual.png)

## Code

[gcn_pubmed_tiny.py](gcn_pubmed_tiny.py), 967 bytes including the model parameters and inference code.

```python
import numpy as n,base64
def predict(x,g):
 x=x**0.25;x=x/n.linalg.norm(x,axis=1)[:,None]
 w=n.frombuffer(base64.b85decode('_lstCcSFf{`k9P*hpU#jo@Hd1MW&dBr|PSQimRvjm6w=^h*sP}xOK{wXm?kKhlrYasdI#NoO+9P$!4mDh`XwniJ2+Ahj+P(iHEA1h<1i%nXH?Mi3c=hnz?s*iJ5eWcD$R5R*83+W_GxAh?iz&dWngxcvpA7c!zg)d5UIehj(U)W{PMqc4W(UXm_e+dWDCYcbJD)r<r(!j+sVyx|xcZhu)mYsi~R1num$mcZrFY=%;weiJ6Ls%!rv~QihqAhI^-GcvFaXc8Yq6ig#vZc8Q6Nc4vr|hj?XYtay2djEHKVnu)28oNAbgj(BAh%XXPtcWG&fiB)%Hhn#nKiiu~+XGdjbe9L!viHMqqcez%qXUC|ycx8&Gr;2H+W_XvVRe5Kch`6h(h<2%{nU`mHd6{{4dC7QYc!_s*u4;&!jEI<Jd5UP6s=0`VhNzxqhlrYqxw&U}hE=DEXNY*3il}(Gsfn7Fn5l`Gh<9cXSc!Rvmx)$unV8Cnm}iPai9?EJW>SfWii%cMnwXiJhj*!DdWf5enW>v)nTL0HnRjM)h`EMkn5e3FmYa62GIx1Lbs>0EnR%LqnN)~~cZZppd5L<Nh>D3)RGEyKc(<78iK%yYW{HQXXPAhInR;e-M9Z3q'),'B')
 x=x@(n.c_[w//16,w%16,w*0+8]-8.)
 i,j=n.array([(u,v)for u in g for v in set(g[u])|{u}]).T
 d=n.bincount(i)[:,None]**-.5
 for _ in range(2):
  a=x*d;x=n.zeros_like(a);n.add.at(x,i,a[j]);x*=d
 return x.argmax(1)
```

## Source data

[Planetoid PubMed](https://github.com/kimiyoung/planetoid/tree/master/data) stores sparse features, one-hot labels and a citation graph in Python pickle files, plus a text list of test indices. The loader checks each download against a fixed digest.

## Test data and split

Of 19,717 nodes, 60 supply training labels, 500 guide model selection and 1,000 supply test labels. The remaining 18,157 nodes contribute graph context. This is a transductive test: features and edges for all papers are visible during training. Only the verifier loads test labels.

## Confusion matrix

The feature-only MLP got 753 of 1,000 right. Removing citation edges from the frozen graph model left 748 correct.

Rows show actual classes. Columns show predictions. Correct: 809 of 1,000.

| Actual / predicted | 0 | 1 | 2 |
| --- | --- | --- | --- |
| 0 | 150 | 14 | 16 |
| 1 | 24 | 346 | 43 |
| 2 | 17 | 77 | 313 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 1,000 (809 correct, 191 errors) |
| Accuracy | 80.90% |
| Balanced accuracy (macro recall) | 81.34% |
| Macro precision | 80.62% |
| Macro F1 | 80.88% |
| Weighted F1 | 80.88% |
| Matthews correlation (MCC) | 0.6997 |
| Cohen's kappa | 0.6986 |

<details>
<summary>Per-class breakdown (3 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 180 | 150 | 41 | 30 | 78.53% | 83.33% | 95.00% | 80.86% |
| 1 | 413 | 346 | 91 | 67 | 79.18% | 83.78% | 84.50% | 81.41% |
| 2 | 407 | 313 | 59 | 94 | 84.14% | 76.90% | 90.05% | 80.36% |

</details>

## How it works

The classifier scores each paper from 500 features, then averages scores over two rounds of degree-weighted citation links, including self-links. Subtracting the third class score leaves two weights per feature. Each takes four bits, so one byte stores both.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy scipy scikit-learn
python verify.py
```
