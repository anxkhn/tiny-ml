# A character model for Shakespeare

Predicts the next character from the previous twelve. The 3242-byte model scored 3.148815591 bits per character.

![A character model for Shakespeare: worked example](./visual.png)

## Code

[microgpt_tiny.py](microgpt_tiny.py), 3242 bytes.

```python
import numpy as n,base64
C="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
W=iter(n.unpackbits(n.frombuffer(base64.b85decode('j9d4zbUrLXe`IjI;<)$fh+q**8k5UC`rAtm*q;~T>9f!y!IeDk4jN$mf9g=Z<4Wh}0BGV_=0e8B!8>Q~z8IjVJns$&<0&uahH;ejE?b8dT)!OMLBs9V1blUH;kn39MIB0U%rYel&Z*m|c~#<RgtT|fKDpy?@&Ud@)kj<ggfGNM?MMIF5}pBZ>0eNjVM~2~;XFqx(!paK>cw?eFB>Yx-Y<;!MHJ{K2@Yuw@kWtfV444&eAom9?oRIzMu^n%hq6+~`6S3mB4O}va|CW;{j~1+K~(Ff=|oWCn7-wxP|yuh7PG!DJP$D17tO!!1AKir$3|f3-{dc$Dh`i-mWd%?d7gt$1dRKo8fW|Me#k!<3nRoAm<wQ={f(;^Na8niDw$h1``{g4@Ekv?gRn`R`V={2#zo)GU5y+3JMBzAAPxBkcA|LOZQYlPI@}&L!>lI=PZ|^ag`>yse2c>S{`iRdAR+$fzk(omtvq9s_<>uz9EHQ}=$RLgFL3`EQncB8NbOF^5qwtlGU*w7S1nHJ;doaqF6$wDM=mPuA$-RzF6${=M=nn5AbiIzO6=iWwJt8|=v*}BDr(?ZH!d3>lCtICgVaHKU+s@btTopSl{lQsC5Vu>yyg(7PfZk&xtxscXg`4-bQC8vL?_YL7pkW%@#Qj%3BUW#k$X{Rj>le-sjNmQ<LrtbmVNc;oja;J+h#;HNc`rQ^?E5F{2?}#t#0IgzOrMU@&|T`VgH+3Th>*(y_YFw?g}56?*%0oxk-M)mL~1Fsbb;8%c1@C5DEtv=Mb`~YOSp8Pk6eu@L=?Ukgs6ey0aT;Jl<Rsjq2Ic?QZ4%@%nOAQ?^y4tG6|<)t-9c)R~DyG1)76Sl$17rsFR9U3VPxxNwNQP0DE8J&{vJ77BZW)RD<Vu{SGm*y9Y(3{1ygPgZPKn=E=<s<GMi%0;H%Q>~I~tGzUok+|BmTG6@0000T1AOHZD!T<mZ+5i9ml3CM=2{E1KbA{Biv^`vR)g`XAZjM;yl)Q0LCmeNUYu4PO*#y>?X~}WvtaZ0WuIRL_tIP^V-t|V@Z#?67$klOeA%@!QwPPa^Dcmy3_fMx0r8c$pD$k}%yn#iWxtyC-{)f2z>ih3#=QVfNIn9eLWShORx7NSyiDYSP*^<mjqjjtZt|>`d4NOSPc32Og?-g~`D1S91{TRUzrJL~kMWu+|o<pMB7cH*Vn!et*vE_2JzcjX0bdULe^u&^n?zO-5Dj3U1%m*4zIL?OX8w5FJ8ZBE(fu0Jy+goOvKF(7|`^>ia^7~6WFwY;|IXziU*3|iH&^??r-Rz|x!j=xeQ*`4?WNP-cNqjgL(@tmND?fb)|4LZjzEgem^yirpnxk6cX_&%wtzlFNu30)cO;O+;s9TPBS|}U}^PW1iM;^n~?nF^Y8xvu?2Ro9s+*~A@zVj1QOZp?JDNl07Q{UM(sq8ocu#8NB%sVVX0gM5rLm?`f9WO_)ewF$9y`u>jeY7`Hf}DuNJWz01V0(y-G<`@XI-+}i2;583-;@4+#o>$)**8bpacKLl*|&6tuQ}tO9ea);6aOHJK34U@&AE=t=A6gEJMUqQJw_lg;9ZDyvlUJAvHFM$JcIJS1t>lC6$!w9KJ@XZc<LlRI~ATbx#S6~V{m&y_YV&HpskgfW3fGo{of-<;2JN>&!5LMr2POX!SL^|GxRpRT}Ii~KYoh&^<6DU8_LR%G`Dx>ozMjys=54yFd9>>F7<dondRg6j-lD7RCxD<X>RoOP#y$&qn^0@Og$c(A<XRlpoP58e|G!C$RVzS{BR5T-LZUgy;2aAPa*2N?hr<=;Boi;=yEf4m-7zwlSKBHMYfVrrTn)%t^RAj-ANQkuzqF-S&87>U?~|%lw-aqE%J)<alL%ge^~ce{i@sM*r~FH-)43A_MgdItA8%7X$P{#Qd+VR#>#+iFw#&i7UTen1!NdO?Wyw3KS^uahpPYgfA{kwt(U_~{I;H(EW~chl}6(Y4qd!%+h&vb|NBbs`rZB8=7Vg8foPNpNm^B8+Mx}!K!^kbAe0EA743h|-15&Rt}RF|)Ps4oecRuC_xbx>d)>%sR-z@mGH;`OfvJYK9R!6yE#eKKMyu4<rD;v_o6AtTnIfwczRu0|_U}Bjdwy|NrFPgNjv$$gxBPkF+p(PK+RtBp$-Bnfe@1`#lG$tL&r+J@tTINt5+nkLKmi5Kta@M3tw;HSxl?tu0!S2Tb<_?F0Scmao!9e}+|GxVdZPiy1#eIpCjq47RM?`9+sqh8^F{08sD6NJYSu~d{%P)xHG90oq{DcM4VMmNLI?KEruxv$AORJ*JCaS=6nPjdc4Z&Ud94'),'B')).reshape(-1,3)@[4,2,1]-4)
def f(i,j,s):return n.fromiter(W,float,i*j).reshape(i,j)*s
E,P,Q,R,O,A,B,U=f(65,16,.12),f(12,16,.03),f(16,48,.14),f(4,12,1),f(16,16,.06),f(16,48,.14),f(48,16,.08),f(16,65,.28)
def l(x):return (x-x.mean(-1,keepdims=True))/(x.var(-1,keepdims=True)+1e-5)**.5
def s(x):
 y=n.exp(x-x.max(-1,keepdims=True));return y/y.sum(-1,keepdims=True)
def model(i):
 t=i.shape[1];x=E[i]+P[:t];d=n.arange(t);d=d[:,None]-d
 q,k,v=(l(x)@Q).reshape(-1,t,3,4,4).transpose(2,0,3,1,4)
 z=s(q@k.swapaxes(-1,-2)/2+R[:,d]-(d<0)*1e6)@v
 x+=z.transpose(0,2,1,3).reshape(x.shape)@O
 return l(x+n.maximum(l(x)@A,0)@B)@U
np=n
def generate(prompt,n,temp=1):
 for _ in range(n):
  i=np.array([list(map(C.index,prompt[-12:] or '\n'))]);prompt+=C[np.random.choice(65,p=s(model(i)[0,-1]/temp))]
 return prompt
```

## Source data

Andrej Karpathy's [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) is a single ASCII text file. [data.py](data.py) checks its hash before splitting it.

## Test data and split

The first 1,003,854 characters supply the vocabulary, weights and baseline counts. There is no separate validation split. The trigram uses the last 100,000 training characters to tune backoff. The final 111,540 characters form the test. Each prediction sees only the preceding 12 true characters, starting with the end of training. Each target counts once.

## Evaluation breakdown

| Model | Bits per character | Perplexity |
| --- | --- | --- |
| microGPT | 3.148815591 | 8.869271383 |
| unigram | 4.829174204 | 28.426689759 |
| bigram | 3.589838359 | 12.040624859 |
| byte-budget trigram | 3.421662414 | 10.715761076 |

## How it works

One decoder block uses four causal attention heads to combine nearby characters. The exporter packs each weight into three bits. The unigram and bigram have no size cap. The pruned trigram gets the entire source budget for binary counts and backoff, excluding its alphabet and code. Lower bits per character and perplexity mean better predictions.

## Reproduce

Run these commands from this folder in a Python 3.11 virtual environment. Leave assertions enabled.

```sh
python -m pip install numpy==2.4.6
python verify.py
```

The verifier checks the saved export. [train_gpt.py](train_gpt.py) contains the training code.
