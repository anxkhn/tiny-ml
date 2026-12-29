# Word vectors for a controlled vocabulary

The model solves analogies across related topics. The 1616 bytes of Python include all learned parameters. Verified result: 100% analogy accuracy.

![Word vectors for a controlled vocabulary: worked example](./visual.png)

## Code

[word2vec_tiny.py](word2vec_tiny.py), 1616 bytes including the model parameters and inference code.

```python
import numpy as n,base64
W="king queen prince princess duke duchess lord lady emperor empress man woman father mother son daughter brother sister uncle aunt bull cow ram ewe stallion mare rooster hen lion lioness france paris italy rome spain madrid germany berlin greece athens japan tokyo china beijing india new_delhi thailand bangkok nepal kathmandu egypt cairo kenya nairobi ghana accra mali bamako uganda kampala walk walked run ran swim swam fly flew jump jumped speak spoke say said tell told ask asked shout shouted write wrote build built draw drew paint painted make made happy sad calm angry proud ashamed brave afraid glad upset big small tall short wide narrow thick thin deep shallow hot cold wet dry sunny cloudy warm cool bright dark mouse mice chip chips disk disks byte bytes server servers atom atoms cell cells gene genes ion ions wave waves apple apples pear pears plum plums lime limes grape grapes".split()
x=n.unpackbits(n.frombuffer(base64.b85decode("QN9Z@(f9ojN4L$nQ#(a4M88=S$KQpz7vD}AQTNI;Q@4C7*G676*Z*(4Wp<An*5^+;%TsSQ!WP*!es2zATsuW)L~m#8bZ{Sc6k|-$&U*!FMQB6`M9W201~x`%4|^PHY~x1tA8Jfn2SF#|MeAhAJoi`YL_uCs2WeJ$OmkLcT<dgV4`~kmMr?FVBx6nQ1nqBY7U+g;=4;05Y-$2;23rqp6zfj;Oz&oU4RS{59&co6OzdB3L}^@3PiqYQP0LS0MRRO#Oy6c_cWf3_frA&)P(hW3"),"B")).astype(int)*2-1
i=n.arange(150)
V=n.c_[x[:480].reshape(15,32)[i//10],x[480:1680].reshape(75,16)[i//2],x[1680:].reshape(10,8)[i//30*2+i%2]]
def rank(v,*w):return [W[j] for j in (-V@v).argsort() if W[j] not in w]
def similar(word,k=5):return rank(V[W.index(word)],word)[:k]
def analogy(a,b,c):return rank(V[W.index(b)]-V[W.index(a)]+V[W.index(c)],a,b,c)[0]
```

## Source data

[train_word2vec.py](train_word2vec.py) lists 15 topics with 10 words each. Adjacent words form a pair. This benchmark uses hand-written groups and requires no download.

## Test data and split

All 150 words supply topic, pair and role contexts during training. There is no validation set. The verifier queries all 150 words twice and tests 1,500 cross-topic analogies. Training sees the underlying relationships but no analogy quadruples. This measures recombination within a known vocabulary.

## Evaluation breakdown

Each cell counts correct answers. The harder neighbor test excludes both the query and its paired word. Random vectors use seed 231.

| Method | Same topic | Without pair | Analogy |
| --- | --- | --- | --- |
| SGNS | 150/150 | 150/150 | 1500/1500 |
| edit | 58/150 | 11/150 | 0/1500 |
| random | 7/150 | 5/150 | 9/1500 |

## How it works

Skip-gram training with negative sampling learns separate codes for topic, pair and role. Words reuse those codes. The model stores only their signs. Vector addition and subtraction transfer a relation to another topic.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy
python verify.py
```
