# Acrobot swing-up policy

Swings a two-link arm up with a binary torque choice. The **100-byte** model achieved **-73.13 mean return**.

![Acrobot swing-up policy: worked example](./visual.png)

## Code

[`acrobot_tiny.py`](acrobot_tiny.py) contains 100 bytes including line breaks.

```python
def act(s):
 x,y,z,w,u,v=s
 return 2*int(y*(-112-130*z)+w*(-90-29*x)+u*(-148+171*z)+v*(170+43*x)>0)
```

## Source data

[Gymnasium Acrobot-v1](https://gymnasium.farama.org/environments/classic_control/acrobot/) generates episodes on reset. Install the [simulator](https://pypi.org/project/gymnasium/1.4.0/) to generate the observations and rewards locally. The six inputs are both joint angles as sine and cosine pairs and two angular velocities.

## Test data and split

The search uses 256 training starts (seeds 0 through 255) and no validation set. The frozen policy runs on 500 fresh starts (seeds 1000 through 1499). Each row groups consecutive test seeds.

## Evaluation breakdown

| Seeds | Mean return | Minimum | Maximum |
| --- | --- | --- | --- |
| 1000 to 1099 | -72.01 | -139.0 | -64.0 |
| 1100 to 1199 | -72.34 | -115.0 | -64.0 |
| 1200 to 1299 | -72.89 | -164.0 | -64.0 |
| 1300 to 1399 | -73.9 | -113.0 | -63.0 |
| 1400 to 1499 | -74.51 | -174.0 | -64.0 |

## How it works

The trainer simulates batches of starts and mutates eight integer weights. The policy combines each joint velocity and sine with angle-dependent gains. The sign picks one of the two extreme torques. The simulator penalizes time below the goal, so higher returns mean faster swings.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model.

```sh
python -m pip install numpy gymnasium==1.4.0
python verify.py
```

Compare the output with [the recorded run](results.txt).
