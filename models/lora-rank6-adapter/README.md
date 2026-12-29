# A rank-six adapter for rotated MNIST

Adapts a frozen digit classifier to rotated, shifted images. The adapter uses 279 bytes plus a 26,340-byte frozen base. It reached 97.52% adapted accuracy.

![A rank-six adapter for rotated MNIST: worked example](./visual.png)

## Code

[lora_tiny.py](lora_tiny.py), 279 bytes.

```python
import numpy as n
def apply_lora(base,x):
 b,a=(n.frombuffer(b'SPed<n`E5e@BG`g9;GBc^ii=e>]>`nE^6DeFh?MsAN2qXd2XKYZliS.vR=:J>c:MKpE_4VWk\\F/7b6@dmBmtd@8hn]h:F6<l+zKnG8_El^7Y.zfJpZg<I3Y=s07:0Md>Vtkmi8vY\\6^DlGI/','B').reshape(2,6,12)*1.-82)*0.0215637
 w=base+b.T@a
 return w@x@w.T
```

## Source data

MNIST contains 28x28 grayscale images and digit labels in gzip-compressed IDX files. [data.py](data.py) downloads the [training images](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz), [training labels](https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz), [test images](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz) and [test labels](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz) and checks their hashes.

## Test data and split

The base and adapter share the official 60,000 training images. There is no validation split. The three evaluations use the same 10,000 official test images. The original experiment added the shift after rotation alone left the frozen score too high. Treat this as a selected transformation.

## Confusion matrix

Rows show the actual label. Columns show the prediction. The diagonal accounts for 9,752 of 10,000 examples.

| Actual | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 971 | 0 | 2 | 1 | 1 | 1 | 1 | 0 | 2 | 1 |
| 1 | 0 | 1123 | 3 | 0 | 0 | 1 | 2 | 2 | 4 | 0 |
| 2 | 4 | 0 | 999 | 2 | 4 | 0 | 3 | 7 | 13 | 0 |
| 3 | 0 | 0 | 1 | 989 | 0 | 5 | 0 | 9 | 3 | 3 |
| 4 | 1 | 0 | 2 | 0 | 953 | 1 | 4 | 5 | 0 | 16 |
| 5 | 3 | 0 | 0 | 11 | 0 | 868 | 3 | 1 | 5 | 1 |
| 6 | 5 | 3 | 1 | 1 | 4 | 8 | 933 | 0 | 3 | 0 |
| 7 | 2 | 3 | 6 | 2 | 1 | 0 | 0 | 1003 | 0 | 11 |
| 8 | 4 | 0 | 1 | 7 | 4 | 7 | 2 | 3 | 940 | 6 |
| 9 | 2 | 2 | 0 | 7 | 8 | 6 | 0 | 7 | 4 | 973 |

| Input and model | Correct | Accuracy |
| --- | --- | --- |
| MNIST | 9745/10000 | 97.45% |
| 180 degrees + cyclic shift frozen | 1234/10000 | 12.34% |
| 180 degrees + cyclic shift LoRA | 9752/10000 | 97.52% |

### Detailed classification metrics

Computed directly from the held-out confusion matrix above.

| Overall metric | Value |
| --- | ---: |
| Test samples (N) | 10,000 (9,752 correct, 248 errors) |
| Accuracy | 97.52% |
| Balanced accuracy (macro recall) | 97.50% |
| Macro precision | 97.50% |
| Macro F1 | 97.50% |
| Weighted F1 | 97.52% |
| Matthews correlation (MCC) | 0.9724 |
| Cohen's kappa | 0.9724 |

<details>
<summary>Per-class breakdown (10 classes: TP, FP, FN, Precision, Recall, Specificity, F1)</summary>

| Class | Support | TP | FP | FN | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 980 | 971 | 21 | 9 | 97.88% | 99.08% | 99.77% | 98.48% |
| 1 | 1,135 | 1,123 | 8 | 12 | 99.29% | 98.94% | 99.91% | 99.12% |
| 2 | 1,032 | 999 | 16 | 33 | 98.42% | 96.80% | 99.82% | 97.61% |
| 3 | 1,010 | 989 | 31 | 21 | 96.96% | 97.92% | 99.66% | 97.44% |
| 4 | 982 | 953 | 22 | 29 | 97.74% | 97.05% | 99.76% | 97.39% |
| 5 | 892 | 868 | 29 | 24 | 96.77% | 97.31% | 99.68% | 97.04% |
| 6 | 958 | 933 | 15 | 25 | 98.42% | 97.39% | 99.83% | 97.90% |
| 7 | 1,028 | 1,003 | 34 | 25 | 96.72% | 97.57% | 99.62% | 97.14% |
| 8 | 974 | 940 | 34 | 34 | 96.51% | 96.51% | 99.62% | 96.51% |
| 9 | 1,009 | 973 | 38 | 36 | 96.24% | 96.43% | 99.58% | 96.34% |

</details>

## How it works

Crop two pixels from each edge and average 2x2 blocks. Rotate the result 180 degrees and roll it two cells down and right. Both axes undergo the same change, so the adapter adds one rank-six update to the projection on both sides. It learns from paired views, then shifted labels. The frozen classifier still requires the separate 26,340-byte `base_model.npz`.

## Reproduce

Run these commands from this folder in a Python 3.11 virtual environment. Leave assertions enabled.

```sh
python -m pip install numpy==2.4.6 scikit-learn==1.9.1
python verify.py
```

The verifier checks the saved export. [train_lora.py](train_lora.py) contains the training code.
