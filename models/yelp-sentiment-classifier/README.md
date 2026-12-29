# Yelp sentiment classifier

Labels a review as positive or negative. The **2986-byte** model achieved **91.960526% accuracy**.

![Yelp sentiment classifier: worked example](./visual.png)

## Code

[`sentiment_tiny.py`](sentiment_tiny.py) contains 2986 bytes including line breaks.

```python
import re,zlib,base64
W={}
i=0
for a,b,c in re.findall('(0*)1(.{4})(.{3})',bin(int.from_bytes(b'\1'+base64.b85decode('?Ru`Nr6Yb|L>5zdX8{2>4_R;x8VJHGmWL9Knk<z_NTM$vewMV7eo=EiY2LZ0IvO!aLpWwy*_3#{h%!<LZ^$KK71F9`*%%lS69W#{6RIFs%`ZA4{J!ECa8-mBJg<xxQnS`?o6-tgB%1*c{o=P!ZKS-*Q_(jGKP3q2+;PG2=v}k}4kQFG4&2gBBL&8E?TN~IebMVauo0Jw@~v4he;kcBA?V8J8^dmI(h18QgIZC*IMuP$d?86}R7w*{tKa&+owDT@jZ39PVVh$YYLscH;AWz}rU})x=B3)Kgeb#7S&J5vnNmVLBGRf{F$erHD1IQhg_QJT(5Qh%Qy^SWGA+(KDYTKd2xQc7@#r3Sv!Cq9mK`OZYA^&?cT3vBClv(N&ejZ_)fABfIJQhmn2XD+rDPJiE-G^Hy1SpF-LJzsG0Dh^3d(E@2m*2LgmWP4r$~!P^rm8OM(I18l1_84aE4tj+@?i@9H$#~4Lci4;W&i5o$kwnt&?VUSY^g?w>)CxCnCU!@}(;y@fy9d1C^4*VTJnbKL)dtQF>9yYi;wa1Ptfe7j}OdA`_LE)ip7`=dQ`~bI}xE(n=oHo_yIckx}*X5@JS5j#@8;4<~iFCZ$Uz?UgFJEd_cjARcy5z95p;Y8bk9>A9j}k}pYzRf#*~dBGF~udWT8?3Bfg!xyOn)hd55AiN<yjaj_^^{gRYLc4ja{V*>jY}ioBDMbZbX4gg*c7e2|UTMNgX~o6JF>1-!ss-tj2(ytVW|fdg+YTr(Dh6(Ktf#ycCI`whvJHpunpl!(rYhsp>d#{q(Wf57+)>AN;Pd*~BVU}NIw>5)37911UN6iA-&0AC&UxC+UYv_sDRfHmG^LHBu|R&4(to*}l8Wt9i*laG!I^-(foG(kQG$<iZ41SL894H7aiu1x$)ew8!Agjt^Nb+Wele=K7}*GvUF?mORCCMmf?lO6<gD*{43wN@A`Qk&5?XTJ{<IIfrj{Nj5eF*LW#t-l1B5qlX(<t({Bjyl8B&eNN!wl3z_hi>^0u6ig4Jb0M3i@gDK!Ns%<LbVP;d7va~B~<0VMoxuRNtCuw!}xWV(cih_gw}PW@ZvT0vPSeD>kjW@MZh2T8{ufvw$?^TJwEBx4_J2tQhcVx4<dlxno9#c%2kg;p;sEg=NVG-#PjVr_g6(*>1uiJg|4q>#H<Mb*hCMl<$!k=>;GDY(&mw_TF)p|vRKN#V_beKKzds&-pFSXL4zu9XhLj-g2n1|{t!Jijv3G0}ys5%?e@3ba?QRT!sHYIS$b$>vTcLbj)+gjqKwf8hIT>aZjpb)?me6V@nfTd3F&H&%E)Fp-l~*s+~saO<SxT3{pyrs-9&M-LS?fs~?)Nk-f_;4jIcV^c(Vr%46l(=O;>U<qAT<-7_nS^#lQP5VZs{;RoNH<;FDZ3NKQ%1Kq)`ZG-W9|>6Xl<2ebw5+2(;~96fwUs+NZ@Zv<m8X`dEYVb`NkX3Ri9w?0AoX0@P5bq}*>vkhK}zVU86PKR@(?Ju<VjWJLo7{&UTD1=oA4Ns5UMF#MBOg!q$M%k2yyP+{b3GVl#&sbmW(iVa_(?(fmn%~w}HWxsDxn7Ma9YDD|Q`%Rx3=bg<?Vd{l=kGOG!v8ja^lq{~7qPvK_yFW+Ys0sv>JF3>auW_&$jy9~64#RkIgLf<)p?T_%boXEfDLN3GDbyPOiRIOyi*mnR&pS~o3fm9Vw5Br9z<wNY0*j7JFp%g6V2q>b-gt|HcD<g8Q{E@Yks*JL8|ii52BNiMS`AYlbJfNyq1HyAZ=odz5&C4Fp<)he!}L68y@e#91~6NZ)DNG38!--*c>Iwu|Ekr{MBwOzNIaP!nqkuaV%RG)IXcoc`+xny`<mJ=t*KQUTGElN-3T}1zy^DHRY4gwb!+oc)0X&|*IZ2LPfmujWvOeP1<sF6U@qajyUIGC;p9@S1xOjTo|-VQcL!agv)l3>xSCoZojV;M|Et4c41*`y89?F9z2<>aoahpa0NsIHO~iO@13F(V^O)#j?}RZ#^t@Pg2JL5JFUmy226@<Od-l8iedPkN<#y~`~ulUaj8?x<h9vs3t!ZO%BVN*>5zsm7}0+DZ9ZLRM;|5dgYLWw>2hSI_xb$;#i84lea2QB{Pi_4SO3PPSljRW_I^EHe+pyJ4hIR!O)=wcG6$Q%&qhDXTtTN!c72Dz@X#|I<q`3(BOU(Sv2(*0R|gELoX`K%gLGW|)4u(!|!z6Hv}RO|}}=EyM_$sXc=1)4U^Y7@TrIH+NV<xDzueO9I4g$h2wQy;{BmR(+iT+0`#TWlAFFVleINdEn{=3@IgKyliDzThh!fWRdL5%FKsUo$|_S4M#T=qk@LqnPnT0*;9+FUdg#Im_t`t!aS|3U|>*&Y-GShD^a#la1QZT`;#GAcPB}QO$jb<?WBCu3bcx+W$7n1CmKOm`kB5GYkjG_D98(1EyWHMB>|~437?TlQDn{~TDXYsx=};~O-oYkDFMOdi<ewhSir#B-J<CCD71Yp)Rt+j8mcv;FJPCFOhp+md=Pe&a=wZ`iYr*X$3T}zWA;&TP}xNy)8@a(pUVBG6^XhS#S5>Cvb_^Fk>-sHHjHA)>f2GI$TiWE30o0vyP2!4%0>nPld&R2&}C6tr(`DHS5m7uq*}n+s)eeHLGWwR9_!xxQl&XZYL)'),'big'))[3:]):
 i+=len(a)*16+int(b,2)
 W[i]=int(c,2)
 i+=1
def predict(s):
 a=[-32.5, -31.9]
 for i in W.keys()&{zlib.crc32(w[:5].encode())%32768 for w in re.findall('[a-z]+',s.lower())}:
  c=W[i];a[c%2]+=[1, 2, 4, 7][c//2]
 return a.index(max(a))
```

## Source data

[Yelp Polarity](https://huggingface.co/datasets/fancyzhx/yelp_polarity/tree/main/plain_text) provides Yelp reviews in Parquet files with text and binary labels.

## Test data and split

A seed-42 permutation reserves 56,000 of the 560,000 training reviews for validation. The other 504,000 fit the weights. The trainer picks the best export on validation accuracy. The official 38,000 test reviews stay separate. The loader does not check for duplicates across splits.

## Confusion matrix

Rows give the true class. Columns give the prediction.

| Actual / predicted | Negative | Positive |
| --- | --- | --- |
| Negative | 17494 | 1506 |
| Positive | 1549 | 17451 |

Correct: 34,945 of 38,000. Positive F1 91.951419%.

### Detailed classification metrics

Computed directly from the held-out confusion matrix above (positive class: **Positive**, negative class: **Negative**).

| Metric | Value | Definition |
| --- | ---: | --- |
| Test samples (N) | 38,000 | 34,945 correct, 3,055 errors (8.04% error rate) |
| True positives (TP) | 17,451 | Correctly predicted Positive |
| True negatives (TN) | 17,494 | Correctly predicted Negative |
| False positives (FP) | 1,506 | Negative predicted as Positive (FPR: 7.93%) |
| False negatives (FN) | 1,549 | Positive predicted as Negative (FNR: 8.15%) |
| Accuracy | 91.96% | (TP + TN) / N |
| Balanced accuracy | 91.96% | (Sensitivity + Specificity) / 2 |
| Precision (PPV) | 92.06% | TP / (TP + FP) |
| Recall / Sensitivity (TPR) | 91.85% | TP / (TP + FN) |
| Specificity (TNR) | 92.07% | TN / (TN + FP) |
| Negative predictive value (NPV) | 91.87% | TN / (TN + FN) |
| F1 score (Positive) | 91.95% | 2 * Precision * Recall / (Precision + Recall) |
| Macro F1 | 91.96% | Unweighted mean of class F1 scores |
| Matthews correlation (MCC) | 0.8392 | Balanced correlation (-1 to +1) |
| Cohen's kappa | 0.8392 | Agreement above chance |

## How it works

The classifier takes the first five letters of each word and hashes the prefix into one of 32,768 buckets. Each matching bucket votes once per review. Four vote strengths and gap coding keep the sparse table small. Word order and repeated words have no effect.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model. The loader downloads missing data to `../../data`.

```sh
python -m pip install pyarrow
python verify.py
```

Compare the output with [the recorded run](results.txt).
