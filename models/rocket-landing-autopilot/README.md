# Rocket landing autopilot

Brakes a simulated rocket and steers it to the pad. The **216-byte** model achieved **1000/1000 successful landings**.

![Rocket landing autopilot: worked example](./visual.png)

## Code

[`rocket_tiny.py`](rocket_tiny.py) contains 216 bytes including line breaks.

```python
def act(s):
 x,y,u,v,i=s
 n=max(1,70-i)
 k=-600/(n*(n+1))
 d=-10*(4*n+1)/(n*(n+1))
 a=k*x+d*u if n>1 else -10*u
 b=max(0,9.81+(k*(y-.03*n)+d*(v+.3) if n>1 else -10*(v+.3)))
 r=max(1,(a*a+b*b)**.5/22)
 return a/r,b/r
```

## Source data

[control.py](control.py) generates a planar point mass under gravity and random horizontal acceleration. The inputs are position, velocity and step number. The simulator checks for ground contact between 10 Hz commands.

## Test data and split

The search uses 128 training starts (seeds 0 through 127) and no validation set. The frozen policy runs on 1,000 fresh starts (seeds 1000 through 1999). Each row groups consecutive test seeds.

## Evaluation breakdown

A landing needs an offset of at most 0.1 m and speed of at most 0.5 m/s at contact. Each group contains 200 runs.

| Seeds | Landed | Max offset (m) | Max speed (m/s) | Mean time (s) |
| --- | --- | --- | --- | --- |
| 1000 to 1199 | 200 | 0.010646568119196382 | 0.32311139499567937 | 7.0 |
| 1200 to 1399 | 200 | 0.011537455256436988 | 0.3129227114096519 | 7.0 |
| 1400 to 1599 | 200 | 0.009164587066553334 | 0.3144948277959452 | 7.0 |
| 1600 to 1799 | 200 | 0.012194890440323 | 0.31625232382118207 | 7.0 |
| 1800 to 1999 | 200 | 0.012017780323684378 | 0.3183431683536738 | 7.0 |

## How it works

The controller solves for the thrust needed to reach the pad with a downward speed of 0.3 m/s. It recalculates after each gust and caps acceleration at 22 m/s². Grid search sets a 70-step horizon. The simulator assumes exact state measurements and instant thrust changes.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model. Running `train_control.py` separately writes the CartPole, MountainCar and rocket policies.

```sh
python -m pip install numpy gymnasium==1.4.0
python verify.py
```

Compare the output with [the recorded run](results.txt).
