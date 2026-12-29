# EuroSAT land cover classification

Identify land cover in Sentinel-2 satellite tiles. The 4,313-byte file scored 92.7407% accuracy.

![EuroSAT land cover classification: worked example](./visual.png)

## Code

`eurosat_tiny.py` (4,313 bytes).

```python
import numpy as n,base64
def predict(x):
 b=base64.b85decode('u`9wZW->c5i7QYo954qrB{)JY0xfkuda%B-tg&S|W-CQ4=PbZ6nk#@T$SW=@DK2R-fhf@|D?Xq#7^=)Z3_Qy?sI7IpQ8=AA8Zaz41}dB_m@FGFP%8H=e=3zJYAh-&PAmW|LN3%O7AY((d$Sugx44}(T{H_jR5<9gD!D4ExGtABggPRtlRh!LA1pyIs3`|5VJ=uLpeybu94e71mnktUFDr8}PA#u1$vezBJTrDc$1qp8hP^Snq%i+Ey*;Y3PCfdv4?MyvAua(enk)(|^DM?Jvn)O=3oO$tQZ9Eb%Pxj4DlH!@94+@Pwk&rqTs;4@-Y$?ipExDC-n6E<9X^b;%C>+uShRjR0X>d3rnW}3O}V_gOEn)hXEYWxwKM@WW;8B0p)~9?L$?Dt2RD>5Y&dVbvMZ;(jXb`&zi+0lNh6UYlS#JZvcjC(ew=dKY<8(7XG1LT`mJ(3Y_nVJ)smV?DCCjK%pwtEve|1%q}t!_wbD5wlFb~1-J_MObdnO|zPBEC#G119osPE~jDibUqLFDyT#?Icw(TR9NZW-XlTo<biAL>?IN5c~ym`j$TR7yB*(8zJ?03y%eRWTgNg8syWR|*=oy%pCJ9M?U5mDb9as<`o4|}y}nN~|?l{Xx6|2r%lrP0M?iA3d%LgbQ3B$A^No<yU%Y?WpwOR3c>wp(oe?OchnsaYLomPsUy$sCdJyIsibl1VI*NhFd-BXTy_qxw33ztp>JV?n5#axK-xISgv)WNt?zyXh>s+S`%X<X*j8W_<oXy6=-mbe%t0`RyArJ!5XiY}-j&kyk5jN345o(u6A2O0#!PkmGH*+pfE-cPCSgMDlh?be28L=~sEYxgC;64XbF3jmspqR~v0aqn1XSjY*M(Pw)HvZ*yDau1P9&I-8d{T$!drNiK?tO5~DC<&Q~p+Q}qwKPN7=>vE?f*4rhQ`_}K+_>I>bX{R>%H{6m&>TNcg-S;fD$E2;u+e#@CX-!wf$7E7B9J;vPhv6zp$n9#`Es{#)P9&Uhr6ZO~(&hiWKA9WQ*xQM;+?vhqvbR%m9lu#EC63vn(8&vIw&O+;oPWz2YvnS@$0U;L<8jy=Q~zR`Cu`0<rqUFol0__%NZggS)v-cjS6ljArvGBbnvP3rCb_k>?IoLA8*L=y+TA~vvf^?`(rzbpo9QG*#am63l5$AYZR@|^*;;8L<@0;3Mget^#-6iClSNG@&O#arSmjFC<dR8kb2qGW3EXZ;YnnIna@`%O)T3@GrgJM@smW!sO3Fz|5=cTG($#E&MI+m_<kx+_n?)jyNgIiyuiDMrjlA4--K%Xv;&MqHji`zxM%!sN$dWlZliPK=Ngn_0tx?Y0cH1?!NaT^pB$7!b@<+GBZJS7zkU*dal36T`O!RKaERm}wa!tKbgw(BC<*rEGo_(l|G@5c&nrc@gYTImj%cJ^RbytU`uEynVv&oZbYmOsT((L7y*zbF`rHZ*!Z(AgeSsN|gGeMc8k&#{fwu&W3bGc07c1tX<#7RXopYs6|ZUv>zHsrTmFLyTElHDDWT{D>7V~R~=ExhJGugQI?3~kEXw%a3-$+O*)45?Whl3TQStsJdbU6M;Aj%w>|J73Ah)Je3`)>|#D$7lbwliUCHt+`~j$7Pn=HIB=!sgUkgscn|cYAK}JjoVv{BveVn;)ux`T1h04w#h{%(J7LRNf$`AOLUdSCsIizmf1J5-DPb79eQ8niAO4RCoTU?BwAS|-@6)Z)|yF3tX5v-a$M!IOCEFI6|J=6ZdUA<PR!E8+>NH(u|@Bu`J8e@-Ih6I(?fjai4$r`8<I&Jl0P(3xSWy46mmr$o{8^Gxm2!IAyT+rH~ihm?PPJM6w%pSj$=EKI`2ui<&x6*nziE6YhrBMGg7vdZyDs0EfP_uZ;{z7p8Yr7G@Md79F|EWw%)S41|8Pxw2Db(&sRO}SuWN{+;=u*MF$nB({FEG(k?j)N=ITXD^rD)VPMAeb^;ZOD{V@)nU%QYjkKJ)OKokr6p}|9jWqK}NbQZH+t485k+!StNU@4oqSEBFuTuPx$83>U<BiF6{_O34*;K=Gd`h!qNi<s#7~GCG8?}bgi71=d$fQ>}EzZ>KmdkB&S!}<nwY$lhh_{-qZ=H=5q_s-^Uaec1O=T)3%6>+aYds#aIHQtFByzX@?N%(B%W8H@nsMD7QTXq+$t99GC6Y3dkvVUM``ofgB#K6xZOJTl`0lUIo%7clmOS)MOZS6)_VQ~rmdm93*L}^&E0^u1*IT2SRMLzj5mA&}R>vLITO_i_bka*@t+^YLsP2}u($Pb=+iRnZ#^%18=l9cn?ni5KM<jCDW0vI0%tb7^C_)cK3TkGXMIzdANo<qZWUt7rj!6`<NhGp46&vSGmA73jyBumcT7a~yQ5MySn<Q>WYK})Ow#{%QB%1^l$}(9cmDh7|OJ$L{WvH`tw%a`ZUv!ddG_FT9)@bFGH7u6M<dZ;(j3Q{B3JXp)({f2{&ci+Fr(tUAWVR}vftgg2M4EM`)H1ZnX}4sOU9PcIq;WXpP019pR@99&<dWO9wp(qxTdpM}qi#1LXaBdmNiC8x;?ziCdIml9-@TeiB`7+}Gg)hp#O+olZFajWk-6`p{p@kM8D-R2b<bUCxhs!G?2+Zrnr!tizM5?|qq0qHj>lqcNiMb~+tmv#{jfTp*5sMVBdRrQmP;EhxAl=pG;Lc?(dv}XRg#lSCUMFYQrkANQtpMPm2F7dP01sQHyn~VC6c!rk+&y`S&MT?3yId^w#j9#NhOavB(p^$ZNED+&t{6*K@Wh0b-8A4OC5>1TV^>WwyNHayCiBf<F?(c(pc?rx16)peeNqtLh1FDfF5Q9<FGX(w#xPHYddyHWs*;1Wgm5IwJfczV@a&yX*Q8gZRLu{S+>ZlNhH)nsLQtK+ipF7t*^h9>l}%zrqb2rc1ta7KWnzlZIU!mPB|kjNO#+0Vv<%^wYMCNz!QnK<W0FGyI;N5M8R#TT(ZkIZbsAF{WXoLBuy!8w#3^-9er)3B#o}%ZK-bF>n(0MC26~Nk*#);-_?;j=Kjm<X}u%6TQrR;tw|=~O&jNy+U;qilmA&}j>L+xCnbrm|J!8Smv^p`O7xb}q)9o}l2qJAH)LfUwsJ(9ZM!8Yy7xs2<F@3JmPsV8qFhO<w!e36+w_`|qMEi_ZIVqZjk?;F$uun~ZE3A!aVsPL`IFyiB9>jQZ6cFpmn4a(+Sg)Ij@f2z-uANAn;@5OZO{LgT<eX?Ds8(gvQ0FKN3FJ9ttGUa-}h#5xh82Q<0z!&w_km2w&RVhbZsqTk<8*ur4y1yn~uv8waFC!dla`~5&vZ_jv~`(rz_V>Y#^4~YBgT3So==NFGQM1c3E$BZ7Y&i+qPZ5wplEewF=tlZTnWFl19>xNi~vSNw&tC*VSLHMys;-Es{d+cIO*%PbmNUZ;`iT-&Y)xNUM@pG?!GNl28AVGSrgEB$n4Cl1QU)$l8)mw$W96b13|ZN}Wx|C6u=(R%+6@wdl3KXpYXGuGrjjrzEY&qLa6lQs`E)cWj2m3|d(9y~!l8`}C2@<f$(5ZzkO~H>AEvGx5&c')
 a=n.frombuffer(b,'<e',164).astype('f');w=(n.unpackbits(n.frombuffer(b,'B',offset=328)).reshape(-1,3)@[4, 2, 1]-4).astype('f')
 def f(x):
  i=j=0
  x=x.reshape(len(x),*x.shape[1:3],-1)
  for c,k,p in[(8,3,2),(12,3,2),(16,3,2),(16,3,1),(20,2,1),(10,1,1)]:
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
 x=(x.astype("f")-100)/40
 y=(sum(f(n.rot90(z,r,(1,2)))for z in(x,x[:,::-1])for r in range(4))).argmax(1)
 return y
```

## Source data

[EuroSAT RGB](https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip) supplies 64 by 64 RGB JPEG tiles. IDs follow alphabetical folder order: AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River and SeaLake.

## Test data and split

The loader sorts 27,000 JPEG paths and stratifies twice with seed 42. Training gets 18,900 tiles, validation gets 4,050 and testing gets 4,050. Hashes fix the file order and model before scoring. Validation selects the checkpoint and calibration. Nearby tiles may cross the split, so this score measures a random tile holdout.

## Confusion matrix

Rows show the true class. Columns show the prediction. Each entry counts test examples.

3,756/4,050 correct (92.7407%).

```text
        0    1    2    3    4    5    6    7    8    9
   0  406    1    6    3    0    7   17    0    6    4
   1    1  444    3    0    0    2    0    0    0    0
   2    8    2  401    1    3    4   15   13    3    0
   3    4    0    4  330   11    3    7    2   14    0
   4    0    0    0    5  362    0    0    8    0    0
   5    6    1    5    0    0  285    0    0    1    2
   6    8    1   36    4    5    1  314    2    4    0
   7    0    0    4    0    5    0    0  441    0    0
   8    8    3    9   10    1    6    5    0  332    1
   9    4    0    0    0    0    1    0    0    4  441
```

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 4,050 (3,756 correct, 294 errors) |
| Accuracy | 92.74% |
| Balanced accuracy (macro recall) | 92.58% |
| Macro precision | 92.64% |
| Macro F1 | 92.58% |
| Weighted F1 | 92.72% |
| Matthews correlation (MCC) | 0.9193 |
| Cohen's kappa | 0.9192 |

<details>
<summary>Per-class breakdown (10 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 450 | 406 | 39 | 44 | 91.24% | 90.22% | 98.92% | 90.73% |
| 1 | 450 | 444 | 8 | 6 | 98.23% | 98.67% | 99.78% | 98.45% |
| 2 | 450 | 401 | 67 | 49 | 85.68% | 89.11% | 98.14% | 87.36% |
| 3 | 375 | 330 | 23 | 45 | 93.48% | 88.00% | 99.37% | 90.66% |
| 4 | 375 | 362 | 25 | 13 | 93.54% | 96.53% | 99.32% | 95.01% |
| 5 | 300 | 285 | 24 | 15 | 92.23% | 95.00% | 99.36% | 93.60% |
| 6 | 375 | 314 | 44 | 61 | 87.71% | 83.73% | 98.80% | 85.68% |
| 7 | 450 | 441 | 25 | 9 | 94.64% | 98.00% | 99.31% | 96.29% |
| 8 | 375 | 332 | 32 | 43 | 91.21% | 88.53% | 99.13% | 89.85% |
| 9 | 450 | 441 | 7 | 9 | 98.44% | 98.00% | 99.81% | 98.22% |

</details>

## How it works

The Base85 string starts with half-precision scales and offsets. Each group of three remaining bits encodes a kernel weight from -4 to 3. The exporter folds batch normalization into those scales and offsets. This lets each channel keep its own range with only eight possible weight values.

`f` slides windows over the batch and multiplies each flattened patch by the current kernels. It applies the channel scales and biases, pools adjacent pairs on both axes when `p` is 2, and clips negative values between layers. The last layer averages each class map over space.

`predict` subtracts 100 and divides by 40. It sums the scores from four rotations of the tile and four rotations of its reflection. This lets one set of kernels recognize roads and fields in different directions.

## Reproduce

Run from the repository root with Python 3.11 in an active virtual environment. The verifier downloads missing data into `data/` at the repository root.

```sh
python -m pip install numpy pillow scikit-learn
python models/eurosat-satellite-cnn/verify.py
```
