# Learning Van der Pol dynamics

Forecasts position and velocity from a single starting state. The 338-byte model scored R² 0.999917701.

![Learning Van der Pol dynamics: worked example](./visual.png)

## Code

[neural_ode_tiny.py](neural_ode_tiny.py), 338 bytes.

```python
import numpy as n
w=n.array([-479, -98308, 100674, 101488, 70655, 75611, 43212, 87457, -74404, 52686, -3526, 1181, 496, -75588, -616, 59673, -409, -51342, -40104, -40260]).reshape(-1,2)/1e5
def f(z):return z@w[:2]+(z@w[2:6].T)**3@w[6:]
def step(z,h=.1):
 z=n.asarray(z);a=f(z);b=f(z+h*a/2);c=f(z+h*b/2)
 return z+h/6*(a+2*b+2*c+f(z+h*c))
```

## Source data

[oscillator.py](oscillator.py) generates Van der Pol trajectories with `x' = v` and `v' = (1-x²)v - x`. Each observation holds two floating-point values at intervals of 0.1. No download is needed.

## Test data and split

Seed 42 generates 96 starts in [-1.8, 1.8). Each training trajectory has 51 observations with Gaussian noise of standard deviation 0.015. There is no validation set. Seed 2026 generates 64 disjoint starts in [-2, 2). Each method receives one exact initial state and predicts 100 clean steps without corrections. Steps 51 through 100 measure extrapolation in time.

## Evaluation breakdown

| Method | Steps | R² |
| --- | --- | --- |
| Neural ODE | 1 to 100 | 0.999917701 |
| Neural ODE | 51 to 100 | 0.999893705 |
| Linear autoregression | 1 to 100 | 0.629004229 |
| Persistence | 1 to 100 | -0.638654072 |

## How it works

A linear term and four cubic units approximate the vector field with 20 weights. Fourth-order Runge-Kutta advances the state. The linear baseline fits one-step transitions from the noisy training observations. Persistence holds the initial state fixed. R² pools errors after centering each target variable separately.

## Reproduce

Run these commands from this folder in a Python 3.11 virtual environment. Leave assertions enabled.

```sh
python -m pip install numpy==2.4.6 scipy==1.17.1
python verify.py
```

The verifier checks the saved export. [train_ode.py](train_ode.py) contains the training code.
