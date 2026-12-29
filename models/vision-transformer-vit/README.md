# Vision transformer for MNIST

Reads handwritten digits from small image patches. The **2171-byte** model achieved **95.54% accuracy**.

![Vision transformer for MNIST: worked example](./visual.png)

## Code

[`vit_tiny.py`](vit_tiny.py) contains 2171 bytes including line breaks.

```python
import numpy as n,base64
W=n.unpackbits(n.frombuffer(base64.b85decode('N#46N+O7GsJg(2?Z_7OV!#qzd+XnYCoKYqWImZF%?dQ!RpKl~~x25xABX)guI;9_#_fd`6rcofon0TX}esuS__VVqspL)0cndWYNn3a0xxs`2o=U5R}7pcAVrO&h9NZj+u@nQd~UzBG3r@cr2>6XSm*s<mh`r?bK3Fl{fsXF9u!b|NtJ5EfSSI}zD6uk?&;|}n8qNqBc8t#jzo62~5k4(R($n<OeeUr+s^Q!%h=H)ZG8$#~^6wVgW#g67*j8J@=`PR?QTdk~mi`D9fu1j*D?j!?H`^NC!zG06O)PLd<AxqvLDf1fsd4WTYfWz>B;6za$t~v-!R{;t5|A2?E565@ave{B)Xm=cbL<B$c5&`vp!!~Cs-aq0nPoMr4Id2V-a-1LW(4&euydQY5OSE#|A>in5C=P<WH+5^b?BWnV0)!w;bU3#i|JDir2mUz0ihL4>+>HbM{&9c*j(r{f_&2dN`oX{)Mrh!F*c{TMCHl1?g)$%@0Sl2wiA62)`NlAI_z^F_?}hq{?+E~N_+x?B6CZeg-(j)gVEh5c3-*K8uC*Muu%T@qx1qzbc9@or{7fU{&$V2UI)k&ma&gT&cDVLA<y?=(JJ&sA!M&!M5Yki0if+l_rl%ZKcYDrvm#R&i(s~%OJDTzL)puB`+)uoo{?EAAsq%6n9144f1!Al@1A!<Z3?QMwC)eduwUMtZ9mQ3v^R>I%cS0f9_qzN*fcvZIC<#@?5xAm?UM2khIO)&ZQ^{MF+iJCPg9y<lwWv)p<&aloV_gEJ|LP12H6NZ}yN*lhX18ATvub`pH+fH}4-lV-ce$DymT-^CrBC?7b}zmv(Ur<-&xeBV;-Z1?w=%Yux3;X?p3<&2pIsZF>I${hwB!Eh$ab0aLb>XRUoAEA`+2^k*yNwqFr}Q^+dx;Yk;$`KH4y%z?`U6Ku~WrK0r*0|_XnCGywCN?<2(aTG#CFrV*LODOaD+8K>hzf-hdbkPsc+JZt+$A^Gk!gKjhhm--pl2RlhFEf7SQ^e;`i!|M|*`gmk~)|2B-z|Hsw)<wNKNuSj_=`_T=cuv4G(r?dFnT^Q&{9;3jkxfiQ!3;qB|A|EdPi4V}!US_<nwX^%uz7=pjI&=Ub7q_l0#t2loYhds14Mrb`J|p0K>kIE(6^!&CFZP|^;zMG(fWJx!!QId&KmPb2zsK+SKNK^2bTQ>{uXvx1r9%Jh@Im;S#rx(z)9hwC>VB{BZ?64#7)ikru0uxw2U6jo$7i)W7k?A<4EwX2YD@HGEOD3>2DiS4TI0q+UfaMaTDLB*>fiI`ZE-JM$|>|un17$2D1Lu&@E(2sghQcyfK(@laqHzYpUdtm#zCyKcJks?{E#>~vY%N`%m*X?LZ%P6bFSOTZ#WjdC!?dp_9MyHu?N9(s6R^k7l+ON6)Yjug*@e7H|NYd0ovch#2HDMAI}{KxA+pS-29)&WPCqxb=A<XOhNW7<a{&FZ|Hl29}CCQqbNM=4R#9u|DalUoP7$;p+)+#@8gMviHG>7lgD4Ix+H&vUZ4'),'B'))[:9612].reshape(-1,3)@[4,2,1]-4
def predict(x):
 i=0
 def w(a,b,s=8):
  nonlocal i
  i+=a*b
  return W[i-a*b:i].reshape(a,b)/s
 def l(x):return (x-x.mean(-1,keepdims=True))/(x.var(-1,keepdims=True)+1e-5)**.5
 x=n.asarray(x).reshape(-1,4,7,4,7).transpose(0,1,3,2,4).reshape(-1,16,49)/255@w(49,12,16)+w(16,12)
 for _ in range(2):
  q,k,v=(x@w(12,36)).reshape(-1,16,3,3,4).transpose(2,0,3,1,4)
  a=n.exp(q@k.swapaxes(2,3)/2)
  x=l(x+(a/a.sum(-1,keepdims=True)@v).transpose(0,2,1,3).reshape(x.shape)@w(12,12))
  x=l(x+n.maximum(x@w(12,24),0)@w(24,12))
 return (x.mean(1)@w(12,10,2)).argmax(1)
```

## Source data

MNIST contains 28 by 28 grayscale digits drawn from NIST handwriting samples. The CVDF mirror provides gzip-compressed IDX [images](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz) and [labels](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz).

## Test data and split

The trainer uses all 60,000 official training images for 40 epochs and saves the final weights. It sets aside no validation images. The verifier reads all 10,000 official test images in batches of 100.

## Confusion matrix

Rows give the true class. Columns give the prediction.

| Actual / predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 971 | 1 | 0 | 0 | 0 | 0 | 2 | 6 | 0 | 0 |
| 1 | 0 | 1126 | 3 | 2 | 0 | 1 | 1 | 0 | 2 | 0 |
| 2 | 12 | 4 | 999 | 1 | 1 | 0 | 2 | 11 | 1 | 1 |
| 3 | 2 | 7 | 16 | 949 | 0 | 18 | 0 | 12 | 3 | 3 |
| 4 | 1 | 4 | 1 | 0 | 946 | 1 | 5 | 4 | 3 | 17 |
| 5 | 14 | 3 | 1 | 17 | 1 | 838 | 5 | 2 | 7 | 4 |
| 6 | 22 | 3 | 2 | 0 | 2 | 2 | 919 | 0 | 8 | 0 |
| 7 | 5 | 7 | 19 | 0 | 0 | 0 | 0 | 987 | 5 | 5 |
| 8 | 29 | 0 | 14 | 6 | 5 | 4 | 9 | 9 | 893 | 5 |
| 9 | 9 | 8 | 1 | 6 | 23 | 5 | 0 | 22 | 9 | 926 |

Correct: 9,554 of 10,000.

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 10,000 (9,554 correct, 446 errors) |
| Accuracy | 95.54% |
| Balanced accuracy (macro recall) | 95.47% |
| Macro precision | 95.60% |
| Macro F1 | 95.50% |
| Weighted F1 | 95.53% |
| Matthews correlation (MCC) | 0.9505 |
| Cohen's kappa | 0.9504 |

<details>
<summary>Per-class breakdown (10 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 980 | 971 | 94 | 9 | 91.17% | 99.08% | 98.96% | 94.96% |
| 1 | 1,135 | 1,126 | 37 | 9 | 96.82% | 99.21% | 99.58% | 98.00% |
| 2 | 1,032 | 999 | 57 | 33 | 94.60% | 96.80% | 99.36% | 95.69% |
| 3 | 1,010 | 949 | 32 | 61 | 96.74% | 93.96% | 99.64% | 95.33% |
| 4 | 982 | 946 | 32 | 36 | 96.73% | 96.33% | 99.65% | 96.53% |
| 5 | 892 | 838 | 31 | 54 | 96.43% | 93.95% | 99.66% | 95.17% |
| 6 | 958 | 919 | 24 | 39 | 97.45% | 95.93% | 99.73% | 96.69% |
| 7 | 1,028 | 987 | 66 | 41 | 93.73% | 96.01% | 99.26% | 94.86% |
| 8 | 974 | 893 | 38 | 81 | 95.92% | 91.68% | 99.58% | 93.75% |
| 9 | 1,009 | 926 | 35 | 83 | 96.36% | 91.77% | 99.61% | 94.01% |

</details>

## How it works

Each of the 16 patches covers 7 by 7 pixels. A learned position vector tells the model where each patch came from. Two blocks of three-head attention let distant strokes interact. The classifier averages the patch vectors and picks the highest digit score. Training gradually rounds weights to three bits so the network learns to work with the packed values.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model. Skip the download if you already have the files in the paths below.

```sh
python -m pip install numpy scikit-learn
mkdir -p ../../data/mnist
for file in t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl -fL "https://storage.googleapis.com/cvdf-datasets/mnist/$file" -o "../../data/mnist/$file"
done
python verify.py
```

Compare the output with [the recorded run](results.txt).
