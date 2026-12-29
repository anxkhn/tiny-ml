# Click-guided digit segmentation

Selects the visible ink of the clicked digit. The **484-byte** model achieved **99.96551% mean Dice**.

![Click-guided digit segmentation preview](sam_preview.png)

## Code

[`sam_prompt_tiny.py`](sam_prompt_tiny.py) contains 484 bytes including line breaks.

```python
import numpy as n,base64
def segment(img,click):
 x=n.asarray(img)/255
 z=n.dstack((x,abs(x-x[tuple(click)]),n.linalg.norm(n.indices(x.shape[:2]).T.swapaxes(0,1)-click,axis=2)/28))
 w=n.frombuffer(base64.b85decode('0RsXR85s})0s<i*83_Lb1jE6>2mbm00r~v>0R8#?`v3j`{QeLY8V&#a{~sG32>|~99wHhH|Nr~^{`~s={`(jn6$lLo4B+46|NQ;^6%iE)00R6N8yyJ(_W}F>0r~|C1mfV`{tE~P-`VE;@$fSJ{`dFu0R0sG_WBnY=jcKI0rc+f0qqp&>i-uM0{'),'b')/16
 return n.maximum(z@w[:112].reshape(16,7).T+w[112:128],0)@w[128:-1]+w[-1]>0
```

## Source data

MNIST contains 28 by 28 grayscale digits drawn from NIST handwriting samples. The CVDF mirror provides gzip-compressed IDX [images](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz) and [labels](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz). [The scene generator](scenes.py) places two or three thresholded digits on a noisy 48 by 48 RGB canvas. Later strokes cover earlier ones.

## Test data and split

Training uses 3,000 scenes (seed 12) with 7,495 digits from the MNIST training split. It samples one even-parity click and 144 pixels per scene. There is no validation set. Testing uses 1,000 new scenes (seed 99235) from the official test split. Of these, 868 have overlaps. Each of the 2,521 visible digits gets an odd-parity click. Parity means the sum of the click coordinates modulo two.

## Confusion matrix

Rows give the true class. Columns give the prediction.

| Actual / predicted | Other | Target |
| --- | --- | --- |
| Other | 5545763 | 145 |
| Target | 53 | 262423 |

The matrix pools pixels across clicks. Dice averages clicks within each scene, then weights scenes equally. Leakage counts selected pixels on other digits as a fraction of their visible ink.

| Measure or baseline | Score |
| --- | --- |
| Dice | 99.96551% |
| leakage | 0.02413% |
| flood | 62.71413% |
| local | 66.50201% |
| RGB flood | 89.80207% |
| global RGB threshold | 99.96572% |

## How it works

A shared 16-unit network scores each pixel from its color, its channel differences from the clicked pixel and its distance from the click. Distinct synthetic ink colors make this easy. A global RGB threshold scores slightly higher. The model borrows the SAM click interface. It has no pretrained SAM encoder, and the test says little about same-color objects or natural photos.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model. Skip the download if you already have the files in the paths below.

```sh
python -m pip install numpy pillow
mkdir -p ../../data/mnist
for file in t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl -fL "https://storage.googleapis.com/cvdf-datasets/mnist/$file" -o "../../data/mnist/$file"
done
python verify.py
```

Compare the output with [the recorded run](results.txt).
