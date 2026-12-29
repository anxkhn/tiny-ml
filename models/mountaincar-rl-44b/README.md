# Continuous MountainCar policy

Builds momentum by pushing in the direction of travel. The **44-byte** model achieved **98.64792395970498 mean return**.

![Continuous MountainCar policy: worked example](./visual.png)

## Code

[`mountaincar_tiny.py`](mountaincar_tiny.py) contains 44 bytes including line breaks.

```python
def act(s):
 return 0.2 if s[1]>0 else -0.2
```

## Source data

[Gymnasium MountainCarContinuous-v0](https://gymnasium.farama.org/environments/classic_control/mountain_car_continuous/) generates episodes on reset. Install the [simulator](https://pypi.org/project/gymnasium/1.4.0/) to generate the observations and rewards locally. Each observation gives position and velocity. The policy returns a continuous force.

## Test data and split

The search uses 64 training starts (seeds 0 through 63) and no validation set. The frozen policy runs on 1,000 fresh starts (seeds 1000 through 1999). Each row groups consecutive test seeds.

## Evaluation breakdown

| Seeds | Mean return | Minimum | Maximum |
| --- | --- | --- | --- |
| 1000 to 1199 | 98.64059995948672 | 98.19999994635582 | 98.82799996507168 |
| 1200 to 1399 | 98.65791996000289 | 98.19599994623661 | 98.82799996507168 |
| 1400 to 1599 | 98.6493599597478 | 98.20799994659423 | 98.82799996507168 |
| 1600 to 1799 | 98.65465995990573 | 98.21199994671345 | 98.82799996507168 |
| 1800 to 1999 | 98.63707995938181 | 98.21599994683265 | 98.82799996507168 |

## How it works

The trainer searches a grid of thrust magnitudes. The chosen policy uses 0.2 when moving right and -0.2 otherwise. It gains speed over successive swings while keeping the action penalty low.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model. Running `train_control.py` separately writes the CartPole, MountainCar and rocket policies.

```sh
python -m pip install numpy gymnasium==1.4.0
python verify.py
```

Compare the output with [the recorded run](results.txt).
