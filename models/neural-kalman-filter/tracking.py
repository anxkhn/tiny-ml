"""Planar robot with saturated steering toward a beacon and random disturbances."""
import numpy as np


def trajectory(seed):
    rng = np.random.default_rng(seed)
    p = rng.normal(0, 12, 2)
    v = rng.normal(0, 1.5, 2)
    positions = []
    for _ in range(160):
        positions.append(p)
        v = .996*v - .3*p/np.sqrt(100 + p@p) + rng.normal(0, .025, 2)
        p = p + v
    truth = np.array(positions)
    obs = truth + rng.normal(0, 5, truth.shape)
    obs[rng.random(len(obs)) < .2] = np.nan
    return truth, obs


def batch(seeds):
    return np.stack([trajectory(s) for s in seeds], axis=2)


def linear(z, q, stiffness=0):
    # Kalman recursion for a damped, optionally spring-loaded velocity model.
    # Same covariance for both axes. Process noise enters velocity before drift.
    x = v = b = 0.
    a, c = 144., 2.25
    result = []
    for y in z:
        s = a + 25
        e = np.nan_to_num(y-x)
        x, v = x+a/s*e, v+b/s*e
        result.append(x)
        k = np.isfinite(y[:, :1])/s
        a,b,c = a-k*a*a,b-k*a*b,c-k*b*b
        v = .996*v - stiffness*x
        x = x+v
        b,c = .996*b-stiffness*a,.996**2*c+stiffness**2*a-1.992*stiffness*b+q
        a,b = a+2*b+c,b+c
    return np.array(result)


def rmse(truth, estimates):
    return np.sqrt(np.nanmean(((truth-estimates)**2).sum(-1)))
