# Woodcut style transfer

Turns a photo into a two-tone print with curved hatching. The **960-byte** model achieved **98.8947% lower mean Gram MSE**.

![Woodcut style transfer preview](style_preview.png)

## Code

[`style_transfer_tiny.py`](style_transfer_tiny.py) contains 960 bytes including line breaks.

```python
import numpy as n,base64
def transform(img):
 x=n.asarray(img,dtype=float)/255
 if x.ndim==3:x=x[...,:3]@[.299,.587,.114]
 y,u=n.indices(x.shape)
 h=n.sin(1.6*u+.9*y+n.sin(.16*y))
 z=n.stack(((x-x.mean())/(x.std()+.03),h))
 a=n.lib.stride_tricks.sliding_window_view(n.pad(z,((0,0),(1,1),(1,1)),'edge'),(3,3),axis=(1,2))
 w=n.frombuffer(base64.b85decode('^7ZrP=lT2s1s44S1Njj8`UCj(`}hg`_5c6_8x9gC^${ZM?g04v0{!^-^a>UK|0nPg7v|#i`2Y3)>jCWo1QrDP0{;N@>-hKm008jx1PmAC1rG)c=Jfdj4*LZG`UxKO00<lR><-@Z`uqg@^85D!`Tz?73H<&D0{8R)@&Eb(@%sDm84VE-_6`L0@ci%j1OM#+@A?b__#OKR>hAmt0Ravh5C0=01nBwp2Knm}{Qvg&0R8y={q6_@6an`Q|M?jH8U6zd6AA(U^$Pdi1pW;U5dsVo1@I664d($5_6h_48Ug_b5AOFE_XYv;_5|td0Qn0H^#Awt1_A&55)=IZ3iS;8_6`RD4H5VM9SIRD|N8&`_xafH_4elR&*uH=tOe-o;~NM5^z!fd@%;Ji(-iO+02dDo0{89q<_`z);Qj#v5)A?n_4f1&`WFK4<No&p6!-i56bbb'),'b')/64
 b=n.einsum('cyxij,kcij->yxk',a,w[:288].reshape(16,2,3,3))+w[288:304]
 return n.uint8(255/(1+n.exp(-n.maximum(b,0)@w[304:-3].reshape(3,16).T-w[-3:])))
```

## Source data

The first 100 JPEGs in the [BSDS500 training tree](https://github.com/BIDS/BSDS500/tree/master/BSDS500/data/images/train) supply the content. [Set5 and Set14](https://github.com/jbhuang0604/SelfExSR/tree/master/data) supply the original high-resolution PNGs. The trainer generates its own [woodcut reference](woodcut.png).

## Test data and split

Training divides 100 resized photos into 3,600 crops of 32 by 32 pixels. There is no validation set. Testing uses all 5 Set5 and 14 Set14 originals at native resolution. Only the shared style target enters both training and scoring.

## Evaluation breakdown

The reduction uses the ratio of mean errors across all 19 images. The last columns show luminance correlation at full resolution and after averaging 4 by 4 blocks.

| Set | Image | Gram MSE before | After | Luma r | Pooled r |
| --- | --- | --- | --- | --- | --- |
| Set5 | img_001_SRF_2_HR.png | 0.002692883779289139 | 8.410561349950716e-05 | 0.7991453692373071 | 0.9981971565267125 |
| Set5 | img_002_SRF_2_HR.png | 0.008612981924561261 | 1.988766771818666e-05 | 0.7700072918293284 | 0.9937226690353045 |
| Set5 | img_003_SRF_2_HR.png | 0.0017843673716766814 | 9.858493028698872e-05 | 0.74841998732782 | 0.9950062367130381 |
| Set5 | img_004_SRF_2_HR.png | 0.006450934768310766 | 0.00010379393330229103 | 0.7626258860572042 | 0.9925204084721024 |
| Set5 | img_005_SRF_2_HR.png | 0.0014999892510745615 | 3.036970582182639e-05 | 0.7967842328532597 | 0.9976277924351092 |
| Set14 | img_001_SRF_2_HR.png | 0.003498445752567572 | 3.303035584196039e-05 | 0.6475323577044232 | 0.9913739724990026 |
| Set14 | img_002_SRF_2_HR.png | 0.002302806879957199 | 3.143256277849068e-05 | 0.7376470582066246 | 0.9940988799868673 |
| Set14 | img_003_SRF_2_HR.png | 0.0022547745261536746 | 4.023796149041833e-05 | 0.7310463503890337 | 0.9929849349233604 |
| Set14 | img_004_SRF_2_HR.png | 0.00225661246763885 | 7.896639759692988e-05 | 0.76827987725072 | 0.9961909894543389 |
| Set14 | img_005_SRF_2_HR.png | 0.001579078194534021 | 2.7345958872077652e-05 | 0.7398438521804811 | 0.9937140124904675 |
| Set14 | img_006_SRF_2_HR.png | 0.006451613356481775 | 0.00010313174115821037 | 0.76271957209734 | 0.9926402608238961 |
| Set14 | img_007_SRF_2_HR.png | 0.005151373687637702 | 4.354208763316529e-05 | 0.7310401200368958 | 0.9903612858585962 |
| Set14 | img_008_SRF_2_HR.png | 0.007604717928175571 | 5.2221900566219206e-05 | 0.7895089817138418 | 0.9979924840793891 |
| Set14 | img_009_SRF_2_HR.png | 0.0025671400498646253 | 4.285318811049615e-05 | 0.7731632674689833 | 0.9960008811532496 |
| Set14 | img_010_SRF_2_HR.png | 0.0047597696877744134 | 2.8361590829247992e-05 | 0.7626060557896779 | 0.995393553234151 |
| Set14 | img_011_SRF_2_HR.png | 0.003561793836863353 | 4.6734106172564735e-05 | 0.7231603322407163 | 0.9898061292998198 |
| Set14 | img_012_SRF_2_HR.png | 0.0025872151698828456 | 5.040226737987019e-05 | 0.7839992851990333 | 0.997293525715149 |
| Set14 | img_013_SRF_2_HR.png | 0.025374989151098582 | 7.898805732521955e-05 | 0.8119850260627929 | 0.9976034777772123 |
| Set14 | img_014_SRF_2_HR.png | 0.0015048130247058606 | 2.8340509097744118e-05 | 0.7891829426670559 | 0.9951692261001646 |

## How it works

A sine wave supplies the hatch pattern, so the network only has to learn how much ink to lay down. A 3 by 3 convolution mixes normalized brightness with the pattern. A second layer maps 16 responses to RGB. The loss compares color and edge correlations at three scales and preserves local brightness. Gram error measures agreement with that reference, not a viewer rating.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model. Skip the download if you already have the files in the paths below.

```sh
python -m pip install numpy pillow
for count in 5 14; do
  dir="../../data/sr_bench/Set$count"
  mkdir -p "$dir"
  for i in $(seq 1 "$count"); do
    file=$(printf 'img_%03d_SRF_2_HR.png' "$i")
    curl -fL "https://raw.githubusercontent.com/jbhuang0604/SelfExSR/master/data/Set$count/image_SRF_2/$file" -o "$dir/$file"
  done
done
python verify.py
```

Compare the output with [the recorded run](results.txt).
