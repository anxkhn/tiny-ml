# Conditional flow matching

The sampler turns Gaussian noise into four point patterns. The 983 bytes of Python include all learned parameters. Verified result: 0.01875566 to 0.03348168 SWD.

![Conditional flow matching](flow_preview.png)

## Code

[flow_gen_tiny.py](flow_gen_tiny.py), 983 bytes including the model parameters and inference code.

```python
from numpy import *
import base64
def sample(c,n,seed=None):
 x=random.default_rng(seed).normal(size=(n,2))
 m=split(frombuffer(base64.b85decode('9rPah9RC{x7z`B<6BZ8{2_FU_`X>J+@GJHx>MZ0f-!0iJ)GW;?$tc4mz8|_Cwj8h%vl6TesRgJ0r~9S!;tk{g;s@sZ==JOH?d$UA`QP{A0ox1J1KJMN71JHmAJQn)E7LRAH`qVhLElE>NaauKQSnsvSNd83Sq57SCk7`4Bo81H9~v4Q6(SKN3nc_6{U`V+?;`IZ=pN%4-xb>k+z#3N+5_A6-16b)-|Ok%?BMg;^xFN}1K0@K58D~x6W$-_A?hUZCif@%VhLXvTPRdCN<lzPGF2s97GVZs`C{r|+*{67z)ZG6tTv`6pBSAAo%)~Zq}-~`w86f%%dFX?>7e<Y37r?9D5W*4LAFf5RLoo2Vd-P}V*o}*0AspFodCMJ0G&p<3;_)V4FwDW4F?Mj2@wnm3J?Ys1r`1n0T}!l^%wOQ@E7V8@E7C{<q_To;SAdU+X343+V<S--|OGx<KOAo>)7+u^wRy%0nQN53C$SL9@8Y(D%v#WFyA}wI`TjMJ_J7uJ{3G2I3+YJE;T1RA3qmG4N3+{{7mvo=Skg2(?ZHU!8N-sv?Z<^s}89Jr~0Vws^P8Iv&_1|!nn(@)u`d3?VkIb2AdR{Af7LxJgG>rRJ&WnWYKEfZtHRR'),'b').reshape(-1,2)/60,[64,144,152])[c]
 for t in arange(64)/64:
  r=1-t;d=r*r+.0049*t*t
  a=(x@m.T-t*(m*m).sum(1)/2)*t/d
  p=exp(a-a.max(1,keepdims=True))
  x+=((p@m/p.sum(1)[:,None]-x)*r+.0049*t*x)/d/64
 return x
```

## Source data

[train_flow.py](train_flow.py) generates pairs of floating-point coordinates from curve equations and adds Gaussian noise. No download is required.

## Test data and split

Each shape gets 921,600 fresh training pairs (1,800 batches of 512), plus 16 initialization points per center. There is no validation split. Independent seeds generate 2,000 reference points, 2,000 model samples and 100,000 points for the Gaussian fit per shape.

## Evaluation breakdown

Sliced Wasserstein distance (SWD) averages 256 projections. Lower is better. Inliers fall within 0.21 of the nearest component. The spiral counts each turn separately.

| Shape | Flow | Noise | Fitted Gaussian | Inliers by component |
| --- | --- | --- | --- | --- |
| Two moons | 0.02363305 | 0.24210503 | 0.11348667 |  981 1011 |
| Concentric rings | 0.02275976 | 0.08906733 | 0.08176432 | 1006  988 |
| Eight Gaussians | 0.01875566 | 0.34194839 | 0.30260793 | 242 242 256 237 253 248 265 245 |
| Archimedean spiral | 0.03348168 | 0.16375496 | 0.08605572 | 1018  969 |

## How it works

Each shape selects a bank of learned points. The same signed bytes act as attention keys and values. At each of 64 Euler steps, the sampler weights nearby points and moves the sample along the predicted velocity. Only the trainer and verifier need the original equations.

## Reproduce

Run these commands from this folder in a Python 3.11 environment. The verifier uses the supplied model.

```sh
python -m pip install numpy scipy pillow
python verify.py
```
