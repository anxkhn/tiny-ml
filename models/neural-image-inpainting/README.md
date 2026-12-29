# Neural image inpainting (964 bytes)

Restores 50% randomly missing pixels in arbitrary grayscale photographs using 64 harmonic diffusion iterations followed by a rotation-equivariant residual neural network. Beats bilinear, median, and harmonic inpainting on both Set5 and Set14 (+1.85 dB over harmonic on Set5, +1.44 dB on Set14).

![Inpainting comparison](./inpaint_preview.png)

## Code

Exact file size: **964 bytes** (`inpaint_tiny.py`, printable ASCII, imports only `numpy` and `base64`).

```python
import numpy as n,base64
def inpaint(img,mask):
 m=n.asarray(mask,bool);x=n.where(m,0,img).astype('f')
 for _ in range(64):
  a=n.pad(x,1,'edge');x[m]=((a[2:,1:-1]+a[:-2,1:-1]+a[1:-1,2:]+a[1:-1,:-2])/4)[m]
 def p(a,k):return n.lib.stride_tricks.sliding_window_view(n.pad(a,k//2,'edge'),(k,k))[m]
 w=n.frombuffer(base64.b85decode('69)1E{}dOo84NI;{|*fXAk_~A{1Wg6{_+m}#P=2V6#w)103`4vLogY^nimTo0ru<o4<R-S3GWjZ3;}`)_sgZs5cSp{4HQ5h8X_?)3kUYJ1d-$O5DXy)^#dFY0rT1I^z;wz#P9p^`w0gC2lvwi{RbWF0NC>mAr#>3?e-5G75FIi@qu2|!Rmq69Q5W23mEOr3IGZs00{>B9OU8)`WgiB0`pZ1(194_9s+^b2M-J8@9Gar;@s!W@zk>M09Enf1OXHC>;5(61FgLGD)P1<Bp@RV2leejC@0#(_0|3n4;JI~5Dg6s0QBwnEU)tS>HWLz=<o0Y_Sh-n?gj}j5ApchF!1L2+vWlG1P$KZf!87t#O}%E'),'b').astype('f').reshape(-1,36)/64
 y=x[m];a=(p(x,5)-y[:,None,None])/16;b=p(m,3)
 for i in range(4):
  z=n.c_[a.reshape(len(y),25),b.reshape(len(y),9)]
  y+=4*((z@w[:,:34].T+w[:,34]).clip(0)@w[:,35]);a=n.rot90(a,1,(1,2));b=n.rot90(b,1,(1,2))
 x[m]=y.clip(0,255);return x
```

## Source data

- **Training images:** BSDS500 training photographs ([BIDS/BSDS500](https://github.com/BIDS/BSDS500)).
- **Evaluation images:** Set5 (5 photos) and Set14 (14 photos) grayscale benchmarks ([SelfExSR](https://github.com/jbhuang0604/SelfExSR/tree/master/data)).

## Test data and split

- Training used only BSDS500 training images; Set5 and Set14 never entered training or tuning.
- Every test image is corrupted with an independent 50% missing-pixel mask generated from fixed public seed `42`.
- A NaN guard verifies that replacing masked ground-truth pixels with `NaN` leaves the output completely unchanged.

## Evaluation breakdown

Mean full-image PSNR (dB) and SSIM at 50% missing pixels (seed `42`, higher is better):

| Method | Set5 PSNR | Set5 SSIM | Set14 PSNR | Set14 SSIM |
|---|---:|---:|---:|---:|
| Zero fill | 9.33 dB | 0.1689 | 8.92 dB | 0.1219 |
| Median filter | 31.28 dB | 0.9310 | 28.49 dB | 0.8922 |
| Bilinear tent kernel | 32.22 dB | 0.9406 | 29.31 dB | 0.9053 |
| Harmonic diffusion (64 steps) | 32.80 dB | 0.9444 | 29.74 dB | 0.9095 |
| **Neural inpainter (964 B)** | **34.66 dB** | **0.9551** | **31.18 dB** | **0.9239** |

## How it works

Harmonic diffusion fills missing pixels smoothly by averaging each hole with its four cardinal neighbors 64 times, but it blurs diagonal edges and fine textures. Around every missing pixel, `inpaint_tiny.py` extracts the centered 5x5 local intensity patch (`a`) and 3x3 binary mask pattern (`b`), then passes that 34-number vector through a tiny 1-hidden-layer ReLU MLP decoded from 288 Base85-packed int8 weights.

The network runs four times on 90-degree rotated versions of the same local patch (`np.rot90`) and sums the residual corrections. Sharing weights across all four rotations gives the model four times the effective directional edge capacity without storing four separate filter banks.

## Reproduce

```bash
python train_inpaint.py
```
