# Digit detection on a grid

The detector finds and labels digits in synthetic scenes. The 3377 bytes of Python include all learned parameters. Verified result: 91.210259% mAP50.

![Digit detection on a grid](yolo_preview.png)

## Code

[yolo_tiny.py](yolo_tiny.py), 3377 bytes including the model parameters and inference code.

```python
import numpy as n,base64
def grid(x):
 a=n.frombuffer(base64.b85decode('m05SI*OrxgOUG!IX_t1I)w&`WhG~{|hI*Hpsi@=}hpLsGsg{UWg^6~TX_>mJs(FZrnR}*&R&|Gnh=_Wcda0Uvr<rGZnV6cXXNf0ZS*b~osR)^Pd52S@IY_99c!-Fad6t+`YFMYLd5DO2dcNd%d3c7Hn2Lyqmv@P~tEzLEhna|oiHU_~h>C|~S$LYKcxPvKcx7gWXLfgonRl3YhIfaVd3T42cZhd*c4v2XW{8M}cXqm3g1d;eF#|w{iHVqdwcA~Uc!_wKh^UuVg}A0@S7(^IhGly0qDB3giid}phlqH2hNEbwn248{h=_@JXqAS8SJ#Jmnr4TKwwj4(iJO^qhlqK1czH#y{Fix`n0AMFmUdQlcb7$Hc&CVs?7YdmRabb3n23pphpVNCXStVoh=_)1h^duUXQx+|I)|u;XorV~h<A90h=_=YhlhrDXLpE+h<Ao&hjxc|hlgi|cxQKqgLOx5-f5|Z$%uG~h?hZdW&(JKh=_Q2sCSyHhKE>bb(n{lmYABG-OIXomS~81h?sy#Mr_Q8cZZmXn09xGsH}X+i<+2)h<jPKi&k02x|@iZn3#BS4p7ioiHV4LSe2Q1c{oyqdpEX<cbAF8c!)}fNxHgsZmE}Pr<sX(sfRa4T)RexW~O+To0o@HJ%NXpn3;EoWF&j+%2O3fif5}~`>cqWi>P;ph<bRJiI|9(nu(Wnm}iB!sfnnnYKfP5cX)`%$at7|h=zDq>6nOkiHLTFc6NnF$C#;zmuG2qiMVGbR%v%>mz4v%Xo|~=%iEV^NLE*gd30uXn0I+~W`=b(n3$TH$7g4Zm}HDc#F%%enp(B!TX&~tcX^kGl4@p=dWfisnB{zTsA+h&TZfp3h=^Htg?ChWiiU`WS!-6ehj)mGh<J#1h<AvHh=_Q3cZrC2h>3`ohj({~h?sYXc$kQXh<SI2h<Jy0h<JyHc!+n0iHC`qm}Z2SiI|6WY=_BunU|Spnu^NInVHCncZiLs$#{r}dU%(KiFt>Jr;3=DczB4Gh^UrmN0>^Lih8!Hd8(!vbeLC)nwgndc9nQ&gqnG!sY{lrc$bH0rFoc$n0a+(DNuNJr+SElnMl|7h<7=*>!^vDs+_uWsfdV}nt8gp$3kXig^8WanpuRohjaa?iHL`Jnx4DIl~iVASgN;HnQvxChl<E%n0cz4%6X`VnunN}hgf!JoT-?JX1S?|nVj5*T6UO;c!-*)c!*?1cz2h0K)O1uXLP5kd1h&OshOxrGl__IXLx02hy|8bR)@&BrgsX7nVE&Sw}*&%c(|K)h{a}hjINeAo2jBHhqh>!s)~uKAtYB7X{nissAtt0gN2!Bm6&>#YDbEBccOiXn3tJ#W@my}h?<Frx~z(dr}&3>h=-YXcZhh1c!!C2mzbG|d5DO3h<JyGh<Jy0h<J#YczB3-czAbrh?j_mc!-F2hj^EVhj)mFh>3W2cV~x)czJhtn23jXn0SbYhj)i~c!!CGcXxP)h=_-Hh=+!Fc6Wz&cZhd*hlgp3hJ1>unuy%Ed3cGJns|A6d6<ZGWp<c&hnR_HXJ)9EnU|TFhlqHIiknr5ny7bYoaw6E<Gj~tR$Q5=dbo<UcZhmucZ$e%JBx~`d1i)%cbS=(nrLTthliMmh=+A(nyQ7Wcc)32h=*tTWv7XE=$mGAVOLj|c6WAYh@1bcxS6_}xteB)d4-l|c6nH6n1_jYXNQHGS(nSJ#=M%BmQ*lv|Nj5{|NobX`Tq|eB>?~a=%%osd6<}p|Nj7H&%alPfyB9)n5(#miRZ*LM}~KXhnK6_sECM&hR2AQc7|<vheNEFnP!WKh-r10sCbEbjhU#2i-?Gbh(yhGHDsy#h<?4+rK2`jh=}{}02_OJdw7_n1{jElh=}N>wuxwXm{yyvh=-_ph=|HUh<K*Qvt?#<mUoDVh=|M0yMw8S00Kv*re#nNH+hz7kdPK52<xhk>_10%mxz9;TKV`sWB>qRQv)K2rg@kJNBiu3?*cJ1Ce3emd3b26%4oeeC&3g<r-*9J_h*-NT>s<`ujz_5`|~ANd3lI+S0aW`R(JpdyZ@PX@2-b<xVYb}wS=dO1ONwNhlq%G0R!xF1T(My^&~@rHXO)!m3VSEs5lS@AN<IG2zQu=h}_@^JjZ)(HkP?(P+*mKi0_v|x_@4LZBQW1mUxJGh(-j^VeM$r5IBZd8G--^c$Z0XCTRNd14*3S|M!=OcW;RR2@l`0g?C0$d1;!vn0aSux;5&n+ROz205y4uc!+tw-_8LDcTx(ejo<i&CwYj4b8C_T8<;`^2X>c-n24EYb%kr3&HwFcS;|q2zL$uXQmUx{0H1rP0LKuBc!-#Gt(sQGQxE'),'u1')
 a=n.stack((a>>4,a%16),1).astype('f').ravel()-8
 x=x[None,4:60,4:60]
 for i,(c,s) in enumerate(zip((8,12,16,15),(8,10,12,10))):
  k=2+(i<3);d=4 if i==3 else 1;l=c*(1+len(x)*k*k)
  w=a[:l].reshape(c,-1)/s;a=a[l:]
  z=n.lib.stride_tricks.sliding_window_view(x,(k,k),(1,2))[:,::d,::d]
  x=n.einsum('ahwij,baij->bhw',z,w[:,:-1].reshape(c,-1,k,k))+w[:,-1,None,None]
  if i<3:x=x.clip(0)
  if i<2:
   m=len(x[0])//2;x=x[:,:2*m,:2*m].reshape(c,m,2,m,2).max((2,4))
 x[1:5]*=10/32
 return x.transpose(1,2,0)
def detect(x):
 r=[]
 for i,z in enumerate(grid(x).reshape(9,15)):
  o,u,v,w,h=z[:5];a=1.550*z[5:]+[-0.362, 1.327, -0.475, -1.5, 0.969, 0.001, -0.035, 0.696, -0.817, 0.198];p=n.exp(a-a.max())
  r.append((1/(1+n.exp(-o))/sum(p),16*(i%3+1)+4*u,16*(i//3+1)+4*v,max(1,12+4*w),max(1,16+4*h),p.argmax()))
 b=[]
 for t in sorted(r,reverse=True):
  s,x,y,w,h,c=t
  if s>.001 and all(max(0,min(w,W,(w+W)/2-abs(x-X)))*max(0,min(h,H,(h+H)/2-abs(y-Y)))<(w*h+W*H)*.27 for _,X,Y,W,H,C in b):b.append(t)
 return b
```

## Source data

[MNIST](https://storage.googleapis.com/cvdf-datasets/mnist/) supplies 28 by 28 handwritten digits and integer labels in gzip-compressed IDX files. [data.py](data.py) places one to three nonoverlapping digits on a noisy 64 by 64 background and records their bounding boxes.

## Test data and split

The generator reserves 6,000 of 60,000 training digits for calibration. It makes 24,000 training scenes from the other 54,000 and 2,000 calibration scenes from the reserve. It draws 1,000 test scenes from 10,000 official test digits. No index repeats within a split. The verifier checks for identical train and test images. Interim test scores informed development, so this was not a blind test.

## Confusion matrix

Average precision uses all confidence scores and matches within each class at IoU of at least 0.5. The matrix uses greedy one-to-one matches across classes at the same IoU and confidence of at least 0.25. It excludes 18 missed boxes and 46 unmatched predictions.

Rows show actual classes. Columns show predictions. Correct: 1,860 of 2,000.

| Actual / predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 189 | 0 | 0 | 0 | 0 | 1 | 4 | 0 | 1 | 0 |
| 1 | 0 | 197 | 0 | 0 | 2 | 0 | 0 | 1 | 1 | 1 |
| 2 | 0 | 0 | 186 | 7 | 2 | 0 | 1 | 4 | 2 | 2 |
| 3 | 0 | 0 | 6 | 186 | 0 | 3 | 0 | 1 | 1 | 1 |
| 4 | 1 | 2 | 2 | 0 | 180 | 0 | 3 | 0 | 0 | 5 |
| 5 | 0 | 0 | 3 | 2 | 0 | 179 | 4 | 3 | 1 | 2 |
| 6 | 6 | 1 | 3 | 0 | 2 | 1 | 182 | 0 | 2 | 0 |
| 7 | 0 | 1 | 9 | 2 | 0 | 1 | 0 | 198 | 1 | 3 |
| 8 | 1 | 0 | 2 | 1 | 1 | 2 | 3 | 0 | 183 | 6 |
| 9 | 2 | 2 | 1 | 5 | 4 | 3 | 1 | 4 | 1 | 180 |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 2,000 (1,860 correct, 140 errors) |
| Accuracy | 93.00% |
| Balanced accuracy (macro recall) | 93.02% |
| Macro precision | 93.04% |
| Macro F1 | 93.02% |
| Weighted F1 | 93.00% |
| Matthews correlation (MCC) | 0.9222 |
| Cohen's kappa | 0.9222 |

<details>
<summary>Per-class breakdown (10 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 195 | 189 | 10 | 6 | 94.97% | 96.92% | 99.45% | 95.94% |
| 1 | 202 | 197 | 6 | 5 | 97.04% | 97.52% | 99.67% | 97.28% |
| 2 | 204 | 186 | 26 | 18 | 87.74% | 91.18% | 98.55% | 89.42% |
| 3 | 198 | 186 | 17 | 12 | 91.63% | 93.94% | 99.06% | 92.77% |
| 4 | 193 | 180 | 11 | 13 | 94.24% | 93.26% | 99.39% | 93.75% |
| 5 | 194 | 179 | 11 | 15 | 94.21% | 92.27% | 99.39% | 93.23% |
| 6 | 197 | 182 | 16 | 15 | 91.92% | 92.39% | 99.11% | 92.15% |
| 7 | 215 | 198 | 13 | 17 | 93.84% | 92.09% | 99.27% | 92.96% |
| 8 | 199 | 183 | 10 | 16 | 94.82% | 91.96% | 99.44% | 93.37% |
| 9 | 203 | 180 | 20 | 23 | 90.00% | 88.67% | 98.89% | 89.33% |

</details>

## How it works

Four convolution layers share four-bit weights across a 3 by 3 grid. Each cell predicts objectness, box geometry and digit scores. The detector suppresses overlapping proposals. The grid limits where digits can appear, and the test excludes occlusion.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy pillow
mkdir -p ../../data/mnist
for split in train t10k; do
  for part in images-idx3 labels-idx1; do
    file="$split-$part-ubyte.gz"
    curl -fL "https://storage.googleapis.com/cvdf-datasets/mnist/$file" -o "../../data/mnist/$file"
  done
done
python verify.py
```
