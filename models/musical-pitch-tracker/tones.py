"""Random additive instruments. Each clip owns a unique seed and timbre."""
import numpy as np


def tone(index, test=False):
    rng = np.random.default_rng([index, int(test), 509])
    u = rng.uniform
    midi = rng.integers(48, 84) + u(-.22, .22)
    f = 440*2**((midi-69)/12)
    t = np.arange(3200)/8000
    vibrato = u(0, .009)*np.sin(2*np.pi*u(4, 7)*t + u(0, 2*np.pi))
    phase = np.cumsum(1+vibrato)*2*np.pi*f/8000
    k = np.arange(1, 15)
    h = k*np.sqrt(1+u(0, .00025)*k*k)
    amp = k**-u(.45, 1.65)*np.exp(rng.normal(0, .45, len(k)))
    family = rng.integers(4)
    if family == 0:  # reed-like, weak even harmonics
        amp[1::2] *= .35
    if family == 1:  # resonant formant
        amp *= 1+4*np.exp(-((f*h-u(800, 2400))/350)**2)
    missing = rng.random() < .4
    if missing:
        amp[0] = 0
    amp[f*h > 3930] = 0
    partials = np.sin(h[:, None]*phase+u(0, 2*np.pi, (len(h), 1)))
    if family == 2:  # plucked strings
        partials *= np.exp(-h[:, None]*t*u(.6, 1.8))
    env = np.interp(t, [0, u(.005, .06), u(.09, .16), u(.25, .36), .4],
                    [0, 1, *([u(.4, 1)]*2), 0])
    x = (amp@partials)*env
    snr = u(-6, 18)
    noise = rng.normal(size=len(t))
    return x+noise*x.std()/noise.std()*10**(-snr/20), midi, missing, snr
