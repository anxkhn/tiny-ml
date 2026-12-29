# Pendulum swing-up control

Swing up and balance a pendulum with a two-part torque rule. The 130-byte file scored -144.3992 mean return.

![Pendulum swing-up control: worked example](./visual.png)

## Code

`pendulum_tiny.py` (130 bytes).

```python
def act(obs):
 x,y,v=map(float,obs)
 return max(-2,min(2,-15.96*y-4.14*v if x>0.77 else (v+1.79*y)*(32.81*(1-x)-v*v+0.63*y*v)*8))
```

## Source data

[Gymnasium Pendulum-v1](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/classic_control/pendulum.py) generates episodes on demand. Each observation contains cosine and sine of the angle and angular velocity. The action is continuous torque from -2 to 2. There are no classes or data files.

## Test data and split

The trainer searches six constants on 200 initial states from seeds 0 through 199. It uses no validation set. The verifier runs 1,000 separate episodes from seeds 1000 through 1999, each lasting 200 steps. Both baselines start from those same states.

## Evaluation breakdown

Each row groups episodes by the absolute starting angle from upright, including the lower bound. Higher return means less total cost from angle, speed and torque. Random torque uses seed 42. The proportional-derivative (PD) baseline applies `-16*sin(angle) - 4*velocity` with the same torque limits.

| Degrees | Episodes | Policy | Random | PD |
| --- | --- | --- | --- | --- |
| 0-60 | 317 | -71.4682 | -946.1636 | -801.8051 |
| 60-120 | 345 | -117.0929 | -1199.2018 | -1474.9282 |
| 120-180 | 338 | -240.6707 | -1548.1695 | -1505.1979 |
| 0-180 | 1000 | -144.3992 | -1236.9398 | -1271.7793 |

## How it works

`act` converts the observation to ordinary floats. When the cosine exceeds 0.77, the controller pushes against the angle and velocity to brake near upright. Farther away, `1-x` measures the height still to climb and `v*v` tracks kinetic energy. The product changes the direction and strength of the swing as the pendulum gains speed. The outer limits cap torque.

The trainer samples candidate constants and updates the search distribution from the best returns. The file only needs the resulting constants and arithmetic.

## Reproduce

Run from the repository root with Python 3.11 in an active virtual environment. The verifier checks each step against an independent calculation of the dynamics.

```sh
python -m pip install numpy gymnasium==1.4.0
python models/pendulum-rl-control/verify.py
```
