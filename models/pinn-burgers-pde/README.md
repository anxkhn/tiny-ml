# A physics-informed solution to Burgers' equation

Approximates a viscous shock from the equation alone. The 290-byte model scored 0.000161841% relative L2 error.

![A physics-informed solution to Burgers' equation: worked example](./visual.png)

## Code

[pinn_pde_tiny.py](pinn_pde_tiny.py), 290 bytes.

```python
import numpy as n
def predict(x,t):
 w=n.array([-1000000, 0, 0, -1000000, 0, 0, 1000000])/1e6
 d=n.linspace(-1.6,1.6,129)
 a=(n.asarray(x)[...,None]+d*n.sqrt(t)[...,None])[...,None]*n.pi*[1,2,3]
 p=n.exp(50*(n.cos(a)@w[:3])-25*n.pi*w[6]*d*d)
 return (p*(n.sin(a)@w[3:6])).sum(-1)/p.sum(-1)
```

## Source data

The [Burgers benchmark](https://doi.org/10.1016/j.jcp.2018.10.045) uses viscosity `0.01/pi`, initial velocity `-sin(pi*x)` and zero endpoint values. [train_pinn.py](train_pinn.py) generates floating-point position and time pairs locally. No reference data download is needed.

## Test data and split

Training uses 384 residual points, including 128 near the shock, plus 97 initial and 97 boundary evaluations. There is no validation set or labeled training solution. An independent Fourier solver in [verify.py](verify.py) supplies 25,600 test values at 256 cell centers and 100 positive times.

## Evaluation breakdown

| Prediction | Relative L2 error | R² |
| --- | --- | --- |
| PINN | 0.000161841% | 0.999999999997 |
| Hold the initial profile fixed | 59.435327949% | 0.646744179163 |

## How it works

The model averages shifted sine waves using weights from cosine terms and a Gaussian kernel. This structure borrows from the Cole-Hopf transform. Training adjusts seven coefficients to satisfy the equation and conditions. Rounding removes the higher harmonics, leaving a compact formula specific to this problem.

## Reproduce

Run these commands from this folder in a Python 3.11 virtual environment. Leave assertions enabled.

```sh
python -m pip install numpy==2.4.6
python verify.py
```

The verifier checks the saved export. [train_pinn.py](train_pinn.py) contains the training code.
