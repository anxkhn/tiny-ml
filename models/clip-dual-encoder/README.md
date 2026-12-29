# Digit retrieval with two encoders

The encoder matches handwritten digits to descriptions of their shapes. The 2868 bytes of Python include all learned parameters. Verified result: 92.29% image-to-text accuracy.

![Digit retrieval with two encoders: worked example](./visual.png)

## Code

[clip_tiny.py](clip_tiny.py), 2868 bytes including the model parameters and inference code.

```python
import numpy as p,re,base64
n=int.from_bytes(base64.b85decode('Tx1bZRkbBGq|jpUECmSBtpu*#eCamUirgq<PnPY|VPWE9ND8m;b#d2ky7{%jhM%A+r6i~QBo?<&cCU$Vv=P7bMV8XUU}In{{0mG1L$U3OtxRqwZJ^cp3+4lVsNT_pNIv`xLLQzH%2UNX8Gemq*}qkyix7F{NTbPqWTn_PydLL&D!9ADs^@r(ca-|$NE4oNY6)#VY&iLflzwMcAQ&w;y~K9q={@PS`;uI)n*JTgO&0%N-k&%x>4Kq_@3n~Rb#g{5$>=cPiPxu$-$8cSvPX_hFz3C8x2tT<vv2HWgK)^>jam=~Y~3io?M->E4Vh6heO9-wvy=#Qsw%Yomm7ZFN$JkK;q0M(vq%H|j2uoPcU#WMxbad0QJqDrBgOn|A7$EahZVI2Re9D?-)i(k%=M&TjEFseuRJ>jR3r4?9{Ok~-njvPnzlENiK;b=RPdLGa_2>`M~Ei)`4p<pKYGWqTjf{IUmQ|oodx}TTA3vJ_PWi-G@%~cOsFxb;y!e<y;(-Ea!L-XKwhaKEs7I66RA@0Zf-}%dRl7o@bj0was?myRl*F%4FuAY5`j08M%}w%0%>_98LS&T-@V8Yy>&LxFZt&&bL^;J+80TF@s(L9n?<ttM7h8-_y&u?$72Ora09*cE9$*nOrvY&Dn}_5{mO=@@Dz~i;KoX@92qkkX(ufb!doc0!MkhyB&2|P%!e<RN1rtkk*ldYi{qWo9&;V+RN2eQRW<RLhP9q<0o$ySz{id8mF66@6PpTCZ1bBpU62n;@jA@|4=I@zI>3DWpL^fmIMXB0r`n&uJ>>;f0e(#`bm%>kh0!f;?($#{Y@MB?F`l^1MN%BL9gOW#bg`*d1fxd=ypf3vwMRGXhJG^15@lRB+}+Kgx|XUPORTZg%r0UYtST6*S*d(#IISYr_esZ`;k!?%AFzOELhJ5gnf2>g2^5TGBe~7}buFTXG7XfybHYRw(0mRXC5JuFNW1|+r>!{_Q@My4HDy6jnRk!PaizdYyZLp^4Km0PfJNB_1*niJQ3}{a#5T++8k^;W8aBLwKS&fa*tsUk|10^aS^x3U8`1D91;54}QRM;j&}6xS2L#YuOW4yW6=Dquo}|=f%Q)Oe1%0jt`i1`6#E4-I>GXQ|uao73U@m4pomC@D#ugPqH!JVhhxo3>_EVKq87Vse<brhUY2rQ^S1w{@IS&!v@tB0@eu$V7j%Am-R~-5K)ria`gDyDOzMp}TJ|Y}Qhh++ti9Wu<a*V_yFCG+sIW8>Eumyo`s;JV#QM-+v%<=NTt{A^DcSr8-0@XuqBH6%qz7`jLCKPzd=v9)T0#8lLx62~UjuS8L9I&p;t0dPUo3(eVqKi9A$Ng*0HLhO6#i%Oh3~#SB-58BU2rrH_L8RnyU$cZRkwYA8kW_GI1KwJQ;>XbF3Sj;07`Na0-x!%&BQhigg_!Svs;xZ{?<o^2d&`lfhmZkNTN+r9d~%sLz>gp!K=AvVVWy7iOEoyCsHByGrd$C(#+v`J+fW3h=l3clWh&`(cxq<(3tZbMS*o4ke!cc94I<y*RdR_YWEPvV*nS90xs_DM;QJ{;dvA3gSMguP8?FZ;4C5vw`hC}%QY*;S(gu7aG|!=b)vfyw$ckX_-4r*jK5P*~%WoiTtI<-$-9#Yb66{9Bq3!_@Ep(soBP^_AT`pvmlOKFM{3T)NpGipz+_J9>Si-qR4D3uwzi@ifBjwyCO!s=6kGMv*#PpvFfSjjDW<zYGr`{ccqL;(LN%ClEvpuX|99uE01HGL#*)Ri+K0UCy#jYN9=s^;p>o)zcI7GME%TD5Z9*^QI_)h+n*d$QE7+HqL>UqcR(FCcGmY@v#cgf$RH1O<S3_}aIKh4%-G~HD}DE%WDK0K!3fTC`oXB@}!8cZJ03C2SQi$xDA2QId{V^=J;P#v;bhM69sI{DP*KLAF#GK=BPN3ZIydi<?wICkSN3zdV#80opGuniS51Uj~DnmLdDK~X?Vex2-S=-bl4OK-XiwpO!LAvh%?0%wT_tqdEqKnYx){&3J#mee*G7MYRZ_V6@|Q^h0E8E$pG$PU4V{XH^u#9WRPHb|6np-3)ngU0'),'big')
def w(a,b):
 global n
 r=[]
 for _ in range(a*b):n,d=divmod(n,7);r.append(d-3)
 return p.reshape(r,(a,b))
A,B,C=w(144,26),w(26,12),w(50,12)
def u(x):
 y=p.linalg.norm(x,axis=-1,keepdims=True)
 return p.where(y,x/p.maximum(y,1e-20),p.eye(12)[0])
def encode_image(X):
 x=p.asarray(X,float)
 a=x.reshape(-1,28,28)[:,2:26,2:26].reshape(-1,12,2,12,2).sum((2,4)).reshape(-1,144)
 return u(p.maximum(a@A,0)@B).reshape(x.shape[:-2]+(12,))
def encode_text(text):
 t=[s[:3] for s in re.findall('[a-z]+',text.lower())]
 return u([t.count(i) for i in 'and ang arc bar bas bel ben cap cir clo cro cur des dia dou eig ell fiv fla fou hoo hor lin loo low nin one ova pai pos rin rou sev six sla squ sta ste str tai thr to top tri twi two upp upr ver zer'.split()]@C)
```

## Source data

[MNIST](https://storage.googleapis.com/cvdf-datasets/mnist/) supplies 28 by 28 handwritten digits and integer labels in gzip-compressed IDX files. [train_clip.py](train_clip.py) builds captions from shape descriptions and sentence templates.

## Test data and split

Training samples from 60,000 images and 140 caption slots. No separate validation split is used. The verifier compares 10,000 official test images with 10 new prompts. It checks that no whole word in the prompts appeared in training captions. Word prefixes can overlap.

## Confusion matrix

Columns identify the digit described by each prompt. The matrix counts one choice per image.

Rows show actual classes. Columns show predictions. Correct: 9,229 of 10,000.

| Actual / predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 945 | 0 | 5 | 2 | 0 | 2 | 17 | 6 | 3 | 0 |
| 1 | 0 | 1090 | 7 | 2 | 0 | 1 | 4 | 8 | 23 | 0 |
| 2 | 1 | 0 | 975 | 15 | 3 | 0 | 7 | 8 | 23 | 0 |
| 3 | 0 | 1 | 4 | 973 | 0 | 7 | 1 | 14 | 10 | 0 |
| 4 | 1 | 0 | 6 | 1 | 947 | 0 | 9 | 11 | 3 | 4 |
| 5 | 4 | 6 | 0 | 29 | 1 | 829 | 13 | 5 | 5 | 0 |
| 6 | 5 | 6 | 2 | 0 | 4 | 5 | 933 | 0 | 3 | 0 |
| 7 | 0 | 2 | 17 | 4 | 0 | 1 | 0 | 1001 | 3 | 0 |
| 8 | 2 | 0 | 3 | 15 | 5 | 22 | 4 | 16 | 907 | 0 |
| 9 | 11 | 1 | 0 | 27 | 58 | 42 | 1 | 234 | 6 | 629 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 10,000 (9,229 correct, 771 errors) |
| Accuracy | 92.29% |
| Balanced accuracy (macro recall) | 92.29% |
| Macro precision | 92.96% |
| Macro F1 | 92.06% |
| Weighted F1 | 92.08% |
| Matthews correlation (MCC) | 0.9154 |
| Cohen's kappa | 0.9143 |

<details>
<summary>Per-class breakdown (10 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 980 | 945 | 24 | 35 | 97.52% | 96.43% | 99.73% | 96.97% |
| 1 | 1,135 | 1,090 | 16 | 45 | 98.55% | 96.04% | 99.82% | 97.28% |
| 2 | 1,032 | 975 | 44 | 57 | 95.68% | 94.48% | 99.51% | 95.08% |
| 3 | 1,010 | 973 | 95 | 37 | 91.10% | 96.34% | 98.94% | 93.65% |
| 4 | 982 | 947 | 71 | 35 | 93.03% | 96.44% | 99.21% | 94.70% |
| 5 | 892 | 829 | 80 | 63 | 91.20% | 92.94% | 99.12% | 92.06% |
| 6 | 958 | 933 | 56 | 25 | 94.34% | 97.39% | 99.38% | 95.84% |
| 7 | 1,028 | 1,001 | 302 | 27 | 76.82% | 97.37% | 96.63% | 85.89% |
| 8 | 974 | 907 | 79 | 67 | 91.99% | 93.12% | 99.12% | 92.55% |
| 9 | 1,009 | 629 | 4 | 380 | 99.37% | 62.34% | 99.96% | 76.61% |

</details>

## How it works

The image encoder pools the center of a digit into 144 inputs. The text encoder counts word prefixes. Both produce unit vectors with 12 coordinates. The highest dot product wins. Packing weights as base-7 digits keeps both encoders in one file.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy torch
mkdir -p ../../data/mnist
for split in train t10k; do
  for part in images-idx3 labels-idx1; do
    file="$split-$part-ubyte.gz"
    curl -fL "https://storage.googleapis.com/cvdf-datasets/mnist/$file" -o "../../data/mnist/$file"
  done
done
python verify.py
```
