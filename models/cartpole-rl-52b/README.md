# CartPole balance policy

Keeps the pole upright with one weighted sum. The **52-byte** model achieved **500.0 mean return**.

![CartPole balance policy: worked example](./visual.png)

## Code

[`cartpole_tiny.py`](cartpole_tiny.py) contains 52 bytes including line breaks.

```python
def act(s):
 x,v,a,w=s
 return int(x+1*v+6*a+2*w>0)
```

## Source data

[Gymnasium CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/) generates episodes on reset. Install the [simulator](https://pypi.org/project/gymnasium/1.4.0/) to generate the observations and rewards locally. Each observation contains cart position, cart speed, pole angle and angular velocity.

## Test data and split

The search uses 32 training starts (seeds 0 through 31) and no validation set. The frozen policy runs on 1,000 fresh starts (seeds 1000 through 1999). Each row groups consecutive test seeds.

## Evaluation breakdown

| Seeds | Mean return | Minimum | Maximum |
| --- | --- | --- | --- |
| 1000 to 1199 | 500.0 | 500.0 | 500.0 |
| 1200 to 1399 | 500.0 | 500.0 | 500.0 |
| 1400 to 1599 | 500.0 | 500.0 | 500.0 |
| 1600 to 1799 | 500.0 | 500.0 | 500.0 |
| 1800 to 1999 | 500.0 | 500.0 | 500.0 |

## How it works

A grid search chooses three integer coefficients. The sign of position plus velocity plus six times the angle plus twice the angular velocity picks the push direction. The velocity terms let the cart react before the pole tips too far.

## Reproduce

Run these commands from this folder in a Python environment. Verification uses the saved model. Running `train_control.py` separately writes the CartPole, MountainCar and rocket policies.

```sh
python -m pip install numpy gymnasium==1.4.0
python verify.py
```

Compare the output with [the recorded run](results.txt).
