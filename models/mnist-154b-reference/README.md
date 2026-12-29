# Two MNIST classifiers in 154 bytes each

Recognize handwritten digits with a 57-character key. Test accuracy for the two 154-byte files: Cranmer: 95.11%; Reproduction: 93.96%.

## Code

`cranmer.py` (154 bytes). The file ends without a newline.

```python
from numpy import*
d=gradient
p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
```

`reproduction.py` (154 bytes). The file ends without a newline.

```python
from numpy import*
d=gradient
p=argmin([*b"++hJV&hI}YjWra$F_ZJ'b!Xnvzq3x[HqoQTD`fw;0u/-3G-R.b%];eJ9P"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
```

## Source data

[MNIST](https://storage.googleapis.com/cvdf-datasets/mnist/) contains 28 by 28 grayscale digits from NIST. Each program expects one floating-point image in `X` and leaves the digit (0 through 9) in `p`. [Miles Cranmer explains the original program here](https://www.youtube.com/watch?v=QZp5xhnp_yk).

## Test data and split

The reproduction searches all 60,000 official training images with seed 154. It ranks keys on training accuracy, with no validation split. Both programs use the same 10,000 official test images. The original key comes from the published program. Its training history is outside this reproduction.

## Confusion matrix

Rows show the true class. Columns show the prediction. Each entry counts test examples.

Cranmer: 9,511/10,000 correct (95.11%).

```text
        0    1    2    3    4    5    6    7    8    9
   0  947    0    8    0    0    1   18    2    3    1
   1    0 1109    5    3    5    1    5    1    6    0
   2   14    0  992   12    0    0    2    6    4    2
   3    1    0   10  958    0   25    0    5    8    3
   4    4    4    0    0  937    0   12    2    1   22
   5    2    1    1   17    1  841    5    0   16    8
   6    7    2    0    0    2    6  937    0    4    0
   7    2    0   35    6    5    1    0  958    8   13
   8    7    4   14   15    7    9    1   11  893   13
   9    8    2    1   11   16    7    3   14    8  939
```

Reproduction: 9,396/10,000 correct (93.96%).

```text
        0    1    2    3    4    5    6    7    8    9
   0  945    0    4    0    2    4   14    1    9    1
   1    0 1103    8    3    3    0    6    0   12    0
   2   22    1  960   14    4    2    2   10   17    0
   3    2    0    5  971    0   14    0   10    5    3
   4    2    8    3    0  937    4   14    0    8    6
   5    1    0    1   19    1  821   14    1   26    8
   6    8    1    5    0    1    7  932    0    4    0
   7    2    6   31    1    1    0    1  934   12   40
   8   16    4    6    5    5   21   24   17  857   19
   9    9    0    0    5   17    6    3   15   18  936
```

## How it works

`d` names the gradient operation. `d(d(X))` measures how strokes change direction. Multiplying by `X` gives bright strokes more weight. The inverse real Fourier transform mixes these values across the image. Transposing, slicing and flattening select 57 coefficients.

Each printable byte supplies ten weights: raise its value to powers 11 through 20 with signed 64-bit integer wraparound. Matrix multiplication gives ten scores, and `argmin` picks the digit. Both files use the same operations. The trainer tries pairs of byte changes to find a new key. The verifier checks every prediction against a batched calculation.

## Reproduce

Run from the repository root with Python 3.11 in an active virtual environment. The commands fetch the test files if needed. To retrain, also download the corresponding training pair to the same directory.

```sh
python -m pip install numpy
mkdir -p data/mnist
for file in t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  test -f "data/mnist/$file" || curl -fL "https://storage.googleapis.com/cvdf-datasets/mnist/$file" -o "data/mnist/$file"
done
python models/mnist-154b-reference/verify.py
```
