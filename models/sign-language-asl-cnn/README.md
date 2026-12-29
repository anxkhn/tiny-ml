# Static ASL hand signs

Recognize 24 static American Sign Language letters. The 2,890-byte file scored 99.1076% accuracy.

![Static ASL hand signs: worked example](./visual.png)

## Code

`sign_lang_tiny.py` (2,890 bytes).

```python
import numpy as n,base64
def predict(x):
 b=base64.b85decode('f-fvIr7(Cl(=#MBsx&?~Fup#rQ$0Vbm@suX;3)#F$}GYx$Smb71}>m3!Yr*UPAf(%iL!68fjCPvVzhlRKcr)?+c4KHaxES%|1N4UP%xt}sV;jhU@e$03olPCMK8TAH9Ac-X0m)fBskGDnmHXZ<Twi|-Zv&U;5kb;+AwM`MK3=vJTOTxv@zx{W-ul&GcXS@g)WsZ`!M+~<U02~Y%G&L3_Bq_u{u9EAux+Ei9Ovlpf$iTh(5hIZ!Rt_c`v#znJ+mn5-+MQATT^IQZef=vM+2ge=g}Z)i{edj5sGYW;;hT(>nPzy*!jXDms=ql{vUO<T(pFG&>eLUpjp`hdQ=8>pEyUM>=ggwK|(TY&z*X(K;_XS~@#9m^uwRayZ8}8N6(_RyJb0g1~P(89n<!cs}l{`Z=63>OhY_%q&knb3JRfK)A6uZ$KA7y6bJ~XEK?k9TBu-w)vFGRjZ{(w$ij*FGY27tBi_8WOB7))>$s;wCQolC6db}wzd3`PNsIY<dQg3lC^7*Nh@F7t(r+}nmHn$w;PJXKT^9~idme`Rcp}7ZFUrOayaYE=w=ce&1yGWk;vqg*&A{@B~r;FmPM>qy4<eUI#)MY{;wnUXsI-&+H9(>pUUG>8zgm2G|pE4x+zqW$6L0`T6~Kg)u$x-#@JRSjI(OWl4~SVJ7#va+_~DDIw=!%xaG38Vy<^Hwn)uW&CJfrWp1}yamgfi^Sd_5WU^ADQn}@dMRaYr<TBYTXJ-6Lxh1yE9FuKgXix9WxvYuHzSbh<l2;wp*BbG7d_L*ztj=dIHB*X9^w!3;dOaj^xgD~_DuO8GK^o=NHlVIoF_POaMaML@7;4f;?0)>Sj^5gd2H^TldwHbwu|FesX=8TlWG=%TO}Q_%vRqZbC9=4sk-aODsr7DK96`4wjki&cM;xAWE|I{bnYk@(?JRCrC7-zKVkIuBI((h2D=jPCj&-hXHDsP8YjxRWdMb30RSKA|rcIlru{8qI?NwJc?Qd6NiP>hVI<2=@ovulrVkxzb#3R~C(}!x)uBzsZn&jQf8d=EgF42|F*qlyvWlFOp+DDdg#cjIy(v`&{1yw96H<fw3B8qCWYCmk1$x?DQ-1<l~Uew!%CgQWm=9$ZsNrc{PIbl&XA;!0Dmg5AAKc{Nw)5*-7ifea<M<Z_Cn|45~wYcMHC@k*7OwA-=QZ*x8=o3=Pp|TfS7DQui+L^XC+r_PJPE@K@NaT$e%C0-RQMnqqJi3;<P`OWAiBjrzN!&kkBT>myl~$B-v1_hv9bIXpZMUY7yDw}#m8T@6jU^eT%V%mGmTo=l$~$CgTI-!Tosvdmj#}+cSzCF?o3?pfV#dL?#|pj6+_py?jw2**6x)tETiUvFMIA2!)Z%)noR{lewxXixIaZO#io*k>vb$uGw(zyv-f{-yk*#E{2OO4ZT`tM?owl61IXy;3oR-}bdw1maXyk5U-L45{jI~rlvk8{TWUkipO{o&DNaLKzT#_{LjX&bex#p_tIboYriMH)X*DghmwT?$5x~F5AT`T@)tIar|j@cerCV8FAtckL#YbTs`>f}xDZH~thyJXposauju8DPIHcC?|EIi{7?+_P3Avvls(7bh;p<MkC4+Qw6DI^}!T+I8ltcElaA%Hr~~o?*jPyJ+)L*<>-*WsW3VGHF|jTP=;W8=6Zcx!V~r=`E5^6_p1Sdg$T0JnfZ2%dw|Zkv7}C#L_|?;=RWle>&_fz#EfGGyW-`RyO00TA+_s?R2+gnpv#c*jd@z-Eqkyk=0s~Od6UsBa%d0a`K$Mwya*OC6jArRyQ<>I^{-7oNUV+xezm&Nv5{4+=i#4CRF52)ZMl#Y>Ej>sz}+Y*<7nNB#}0oHB96tChbzqcXGglZdqfow<T%YWw&DM@l>NIrh}C!HLg94`N@-wsijXnB_<b~jTzTL+a6|Eq?uOB-nQcHy4#KQWjbk+s!3w*-sNeh+_L)>jpp8O)i1TD>xxUWd%GNwe_@3;oa$E^jk}bMGaqU<i=90*ZMkHPyYg|RUU>Hst4Z8)NV;7%>TWqaX~^WZHnN+k6K+WymUS*luH$Xi-mynJHO!mxPisx3vTw?Zo2Hac<m5_L+W')
 a=n.frombuffer(b,'<e',172).astype('f');w=(n.unpackbits(n.frombuffer(b,'B',offset=344)).reshape(-1,3)@[4, 2, 1]-4).astype('f')
 def f(x):
  i=j=0
  x=x.reshape(len(x),*x.shape[1:3],-1)
  for c,k,p in[(8,3,2),(10,3,2),(14,2,1),(16,2,1),(14,2,1),(24,1,1)]:
   l=j+x.shape[3]*k*k*c
   x=n.lib.stride_tricks.sliding_window_view(x,(k,k),(1,2))
   t=w[j:l].reshape(c,-1)
   x=(x.reshape(-1,t.shape[1])@t.T).reshape(*x.shape[:3],c)*a[i:i+c]+a[i+c:i+c*2]
   i+=2*c;j=l
   h=x.shape[1]//2
   if p>1:
    for d in(1,2):
     z=x.swapaxes(1,d);x=n.maximum(z[:,:2*h:2],z[:,1::2]).swapaxes(1,d)
   if j<len(w):x=x.clip(0)
  return x.mean((1,2))
 x=(x.astype("f")-128)/64
 y=(sum(f(n.roll(x,(i,j),(1,2)))for i,j in [(0,0),(0,1),(0,-1),(1,0),(-1,0)])).argmax(1)
 return y+(y>8)
```

## Source data

[Sign Language MNIST from Kaggle](https://www.kaggle.com/datasets/datamunge/sign-language-mnist) stores a letter ID and 784 grayscale pixels per CSV row. Each image is 28 by 28. IDs use A = 0 through Y = 24, skipping J = 9. J and Z require motion.

## Test data and split

A stratified split with seed 42 divides the 27,455 training rows into 24,709 training and 2,746 validation images. Augmented versions of a pose can cross this internal split. The verifier checks the frozen model hash and uses the separate 7,172-row official test CSV. This split gives no guarantee about unseen signers.

## Confusion matrix

Rows show the true class. Columns show the prediction. Each entry counts test examples.

7,108/7,172 correct (99.1076%).

| Letter | Precision | Recall | Support |
| --- | --- | --- | --- |
| A | 100.00% | 100.00% | 331 |
| B | 100.00% | 99.77% | 432 |
| C | 99.68% | 100.00% | 310 |
| D | 100.00% | 99.59% | 245 |
| E | 95.95% | 100.00% | 498 |
| F | 100.00% | 100.00% | 247 |
| G | 98.55% | 97.41% | 348 |
| H | 98.63% | 98.85% | 436 |
| I | 98.97% | 100.00% | 288 |
| K | 99.70% | 100.00% | 331 |
| L | 100.00% | 100.00% | 209 |
| M | 97.39% | 94.67% | 394 |
| N | 100.00% | 96.56% | 291 |
| O | 100.00% | 99.59% | 246 |
| P | 100.00% | 99.42% | 347 |
| Q | 98.80% | 100.00% | 164 |
| R | 100.00% | 100.00% | 144 |
| S | 100.00% | 100.00% | 246 |
| T | 98.75% | 95.56% | 248 |
| U | 100.00% | 100.00% | 266 |
| V | 100.00% | 100.00% | 346 |
| W | 100.00% | 100.00% | 206 |
| X | 95.70% | 100.00% | 267 |
| Y | 100.00% | 99.10% | 332 |

```text
      A   B   C   D   E   F   G   H   I   K   L   M   N   O   P   Q   R   S   T   U   V   W   X   Y
  A 331   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0
  B   0 431   0   0   0   0   0   0   0   1   0   0   0   0   0   0   0   0   0   0   0   0   0   0
  C   0   0 310   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0
  D   0   0   0 244   0   0   0   0   0   0   0   0   0   0   0   0   0   0   1   0   0   0   0   0
  E   0   0   0   0 498   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0
  F   0   0   0   0   0 247   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0
  G   0   0   0   0   0   0 339   6   0   0   0   0   0   0   0   1   0   0   2   0   0   0   0   0
  H   0   0   0   0   0   0   5 431   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0
  I   0   0   0   0   0   0   0   0 288   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0
  K   0   0   0   0   0   0   0   0   0 331   0   0   0   0   0   0   0   0   0   0   0   0   0   0
  L   0   0   0   0   0   0   0   0   0   0 209   0   0   0   0   0   0   0   0   0   0   0   0   0
  M   0   0   0   0  21   0   0   0   0   0   0 373   0   0   0   0   0   0   0   0   0   0   0   0
  N   0   0   0   0   0   0   0   0   0   0   0  10 281   0   0   0   0   0   0   0   0   0   0   0
  O   0   0   1   0   0   0   0   0   0   0   0   0   0 245   0   0   0   0   0   0   0   0   0   0
  P   0   0   0   0   0   0   0   0   0   0   0   0   0   0 345   1   0   0   0   0   0   0   1   0
  Q   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0 164   0   0   0   0   0   0   0   0
  R   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0 144   0   0   0   0   0   0   0
  S   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0 246   0   0   0   0   0   0
  T   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0 237   0   0   0  11   0
  U   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0 266   0   0   0   0
  V   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0 346   0   0   0
  W   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0 206   0   0
  X   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0 267   0
  Y   0   0   0   0   0   0   0   0   3   0   0   0   0   0   0   0   0   0   0   0   0   0   0 329
```

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 7,172 (7,108 correct, 64 errors) |
| Accuracy | 99.11% |
| Balanced accuracy (macro recall) | 99.19% |
| Macro precision | 99.25% |
| Macro F1 | 99.21% |
| Weighted F1 | 99.11% |
| Matthews correlation (MCC) | 0.9907 |
| Cohen's kappa | 0.9907 |

<details>
<summary>Per-class breakdown (24 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 331 | 331 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| B | 432 | 431 | 0 | 1 | 100.00% | 99.77% | 100.00% | 99.88% |
| C | 310 | 310 | 1 | 0 | 99.68% | 100.00% | 99.99% | 99.84% |
| D | 245 | 244 | 0 | 1 | 100.00% | 99.59% | 100.00% | 99.80% |
| E | 498 | 498 | 21 | 0 | 95.95% | 100.00% | 99.69% | 97.94% |
| F | 247 | 247 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| G | 348 | 339 | 5 | 9 | 98.55% | 97.41% | 99.93% | 97.98% |
| H | 436 | 431 | 6 | 5 | 98.63% | 98.85% | 99.91% | 98.74% |
| I | 288 | 288 | 3 | 0 | 98.97% | 100.00% | 99.96% | 99.48% |
| K | 331 | 331 | 1 | 0 | 99.70% | 100.00% | 99.99% | 99.85% |
| L | 209 | 209 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| M | 394 | 373 | 10 | 21 | 97.39% | 94.67% | 99.85% | 96.01% |
| N | 291 | 281 | 0 | 10 | 100.00% | 96.56% | 100.00% | 98.25% |
| O | 246 | 245 | 0 | 1 | 100.00% | 99.59% | 100.00% | 99.80% |
| P | 347 | 345 | 0 | 2 | 100.00% | 99.42% | 100.00% | 99.71% |
| Q | 164 | 164 | 2 | 0 | 98.80% | 100.00% | 99.97% | 99.39% |
| R | 144 | 144 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| S | 246 | 246 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| T | 248 | 237 | 3 | 11 | 98.75% | 95.56% | 99.96% | 97.13% |
| U | 266 | 266 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| V | 346 | 346 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| W | 206 | 206 | 0 | 0 | 100.00% | 100.00% | 100.00% | 100.00% |
| X | 267 | 267 | 12 | 0 | 95.70% | 100.00% | 99.83% | 97.80% |
| Y | 332 | 329 | 0 | 3 | 100.00% | 99.10% | 100.00% | 99.55% |

</details>

## How it works

The Base85 string starts with half-precision scales and offsets. Each group of three remaining bits encodes a kernel weight from -4 to 3. The exporter folds batch normalization into those scales and offsets. This lets each channel keep its own range with only eight possible weight values.

`f` slides windows over the batch and multiplies each flattened patch by the current kernels. It applies the channel scales and biases, pools adjacent pairs on both axes when `p` is 2, and clips negative values between layers. The last layer averages each class map over space.

`predict` subtracts 128 and divides by 64. The original image and four one-pixel shifts share one network. The code sums their scores and adds one to winning indices above 8 to skip J.

## Reproduce

Run from the repository root with Python 3.11 in an active virtual environment. The verifier downloads missing data into `data/` at the repository root.

```sh
python -m pip install numpy pillow scikit-learn
python models/sign-language-asl-cnn/verify.py
```
