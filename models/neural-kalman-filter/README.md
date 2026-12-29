# Neural Kalman filter

Tracks a moving point through noisy and missing observations. The **462-byte** model achieved **2.5025773101769877 all-frame RMSE**.

![Neural Kalman filter: worked example](./visual.png)

## Code

[`kalman_neural_tiny.py`](kalman_neural_tiny.py) contains 462 bytes including line breaks.

```python
import numpy as np
def track(z):
 x=v=b=0.
 a,c=144.,2.25
 out=[]
 for y in z:
  s=a+25
  e=np.nan_to_num(y-x)
  x,v=x+a/s*e,v+b/s*e
  out.append(x)
  k=np.isfinite(y[..., :1])/s
  a,b,c=a-k*a*a,b-k*a*b,c-k*b*b
  r=np.sum(x*x,-1,keepdims=True)
  v=.996*v+x*(-0.0297642*1+0.004084751*np.tanh(r/60)+0.00851477*np.tanh(r/220)+0.007566654*np.tanh(r/800)+0.005653302*np.tanh(r/3200))
  x=x+v
  b,c=.996*b,.996**2*c+5.62341e-05
  a,b=a+2*b+c,b+c
 return np.array(out)
```

## Source data

[tracking.py](tracking.py) simulates a robot steering toward a beacon. Each trajectory contains 160 pairs of true coordinates and noisy observations. Missing observations use NaN.

## Test data and split

Training uses 400 trajectories (seeds 0 through 399). Validation uses 100 (400 through 499) to tune process noise and the linear baselines. Testing uses 500 (1000 through 1499). Each seed generates a new path and measurement noise.

## Evaluation breakdown

The simulator withheld 19.775% of observations. RMSE uses Euclidean position error. Compare the raw sensor only on frames where it reported a position.

| Frames | Estimator | RMSE |
| --- | --- | --- |
| Observed | Raw | 7.069792385293408 |
| Observed | Neural | 2.351294031532107 |
| All | Neural | 2.5025773101769877 |
| All | Linear velocity | 4.833657755610199 |
| All | Linear spring | 3.577574798156561 |

## How it works

Four tanh responses to squared distance approximate how steering weakens far from the beacon. A least-squares fit sets their weights. Both axes share the same law and covariance. The filter predicts through missing frames and corrects position and velocity when observations resume.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model.

```sh
python -m pip install numpy
python verify.py
```

Compare the output with [the recorded run](results.txt).
