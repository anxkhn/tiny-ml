# Dense retrieval over short facts

The retriever selects an answer from a fixed set of facts. The 2494 bytes of Python include all learned parameters. Verified result: 92.00% recall@1.

![Dense retrieval over short facts: worked example](./visual.png)

## Code

[rag_tiny.py](rag_tiny.py), 2494 bytes including the model parameters and inference code.

```python
import re,base64,zlib,numpy as n
d,w,v=zlib.decompress(base64.b85decode("c-mD}zi%8x6pq9na3#=fBqT~C8$@zS<0L2nV#mZ7BzLp3Z+9o2omu9`*%!T<5(*@vR8(nPQX$&3E+~<ZQbL+Y_aB7s&7OVEjBb41+nM*?_kHi1T?#sf<-9V^Q5bwo)o7KY#NUz2abER4CE7gQRRIr8@UHTwrlBh4&?-&*RUS>EFt4l%-L(w|D&^qj)foI>9Jy2l<GRSZ-s9;PDy077SVfh{S{%R!8IP^k%2qL{zz>32n1loe6=S7R3Q8yA9X~Q%pXSxp?c1N<-um>jTh;JML>1LS>6`~X@YyxkMY>nc$Z;oXL6N^#CCi6fkNNTGvLi%O390GI<)Nlf-Qow{VrN_qwYSwy=KDqsUJlbL)F@nsB~r6|e{W}A;RH(9t$joMkWde5&BGY0+Irvcql{|tnu-;jN-iDo-JlHO0`P^;5nEjf-tyO`akRwCt+7aQeZW2#@Nwx<PtoAVdyluO<bit!D)?S+eeh$yv=%`Ek*h}24ZxXqP4c=&;=!nSwe#(Mb#)3qF}06=Ae>icV;i9-k#UjtC<nhzjw%gS_^xqEBvPwLRXXwfWM_9?Exc99SSTR*pitGl{lhtGB%L7`FcDM8g{sI0N$F#e26O?6S`+Za=fvM+$~0d;c;}b<dk6EX@dJ>GQty}h@us#u5<7rQ9JAw6Z_hoc#EFKHxXCebpoT;Ff@R6I>5yG#6fhAHajjevxdo}2d+*1{MlX4irS`+9I6>Kw8@05CPgEEZH~z$N>jRYD1xSm>Y^@xEFxCtv@hChwjw2yF2{*_qu=55vFH9Yj>>o0M5sLsgCQ<{}0qOS=xXwsDj)ql@hulGi{FF|}@<5`uF_1RA1SOt38W6cxp(zWoG*>`KDc(3l!ixWR1Xzx1#4xN4nw_DC1#xS$X?Vy{<KP^7Vr2qr$RjbGj>^e?1Vs^ejRqeKr{1_@tUh;~ffoTB6oI;+Q|b2<g%^N^HA+noC-4%`3s;P02_5^;!5dg<10EDI_gwVH!2$cAT(oQkAk5Kpcm&<55j-aOfEUx@t9PL283iAw^p-^ep3&+k5^xSmPVEBtX%WDWrA|)xq5?4BR-RiaV?gsFm`ENa89=3)1{C!0LjeNa$WEbMgdjh?31v_n4Hx4?3IeSUl4MzdgxJ?oG@ufUm8oq>GmL<WG!UeCD=)-oSu7Ruglrta*+j&R;o$Z0lA|}4pNhe9an~Ya1293T5R9XWy>b+@74bn(MXbOEK8xJ(T(Q>#ULzHOgIf)oARquEoz}?3c@fY`+8XW8#d5j!jRDaLb|8xpMGZhXA}U}<o3(NR<S&;2b}X<pJ5id-jj6d9F%E_+0~u*H5gUBBw45)eqMx9WXIT9+$?FG^D00E7Ky=N;shKPdBtWtk2QS+3keqN*Y}k_EI#Mv6ld3Ioac*fE?yRU$dIm`70O!y>43H<kV&AqALXmgG*8m`D0q%elEKiPH<O|xwF7;C5_~PtXrD0&+D5Sgtt0|3M44&gLEMq#Au?a_D8@?B}=VLK{1O}rCH!I9Wd<1zeq@Hqh6^DsaqakbQt;R%<-z=pEtpUEdM*pfba&c~1Vp%iGMFpM8rNHGPDE-H%6sRD5goME1RZ%*S)hTq-5N;2_TPLI`Xq0OKD=vwtQ-{JI3|oWR#M31ze+a4xG_H#c1q2whN{YqC(Mk|dfU!ZgeNGLZ_;8HI3r5_K1Tip!LPppk3>P1C33{C68eu<5fKl9gx@gL80(^t`$qbUETvjC&bMw56i!z?C$Eu7MSK}qd8OGZi(>y<%=Ee3jpSROo&1Akf+RT@Crg>(jd3bGX%UEr1w{80`KJ5(SXg%(fVK8o727NmP-M$QZAt6h^)n&LlFE`ViU7u3pRK*{EN~PP|?^b-h>Z7B}nm6OuAI}d3fxmvgO6SJw!z&!#e|>ndD@m=cu=sFqHv2nFh^*e5{+^lV?VDF`UTxAmGqcroY>3vlVEpo1TL#{l{ruBxJ&ukJ4z6Q#iPL6WCWsTy&kwJXJfE$uBX@nyR+~8?`Oilm{I|hT^da~NDxv~mUf33XC2!$SGLuY%Cy5{@$?pFFL0{n_")).split(b'!',2)
D=d.decode().split('|')
V=n.unpackbits(n.frombuffer(v,'B')).reshape(-1,16)*2-1.
V[:115]*=2
E=dict(zip(w.decode().split('|'),V))
def encode(q):return sum((E[g] for g in {i[:j] for i in re.findall('[a-z]{3,}',q.lower()) for j in(5,6)} if g in E),V[0]*0)
def search(q,k=3):return [D[i] for i in (-V[-30:]@encode(q)).argsort()[:k]]
def answer(q):
 if encode(q).any():return search(q)[0]
```

## Source data

[train_rag.py](train_rag.py) contains 30 facts and their paraphrases. [questions.txt](questions.txt) holds one test query per line, five per fact in document order. No download is required.

## Test data and split

The trainer uses each fact and five training questions per fact (150 questions). It reserves one more per fact for development (30). The verifier checks that all 150 test questions are distinct after tokenization and differ from training and development questions. The facts themselves are shared.

## Evaluation breakdown

Overlap means a query shares a whole token with its answer. Three abstentions count as misses at both cutoffs.

| Top k | Overlap | Hits | Misses |
| --- | --- | --- | --- |
| 1 | zero | 135 | 12 |
| 1 | shared | 3 | 0 |
| 1 | all | 138 | 12 |
| 3 | zero | 142 | 5 |
| 3 | shared | 3 | 0 |
| 3 | all | 145 | 5 |

## How it works

A ridge regression maps word prefixes to 16-dimensional sign vectors. Each document stores a prototype built from its fact and training queries. The model sums query vectors and ranks prototypes by dot product. It returns the winning fact verbatim and abstains when the query vector is zero.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy
python verify.py
```
