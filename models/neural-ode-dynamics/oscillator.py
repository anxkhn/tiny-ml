"""Independent Van der Pol simulator. Only the training observations get noise."""
import numpy as np
from scipy.integrate import solve_ivp

DT = .1
STEPS = 50


def simulate(start, steps):
    def system(t, z):
        x, v = z
        return v, (1-x*x)*v-x

    times = np.arange(steps+1)*DT
    return np.stack([solve_ivp(system, (0, times[-1]), z, t_eval=times,
                               rtol=1e-11, atol=1e-12).y.T for z in start], axis=1)


def training():
    rng = np.random.default_rng(42)
    start = rng.uniform(-1.8, 1.8, (96, 2))
    clean = simulate(start, STEPS)
    return start, clean + rng.normal(0, .015, clean.shape)
