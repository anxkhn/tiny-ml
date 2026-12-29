import numpy as np

from data import HERE, speech


def load(name, limit):
    code = (HERE/name).read_bytes()
    print(f'{name}: {len(code)} bytes')
    assert len(code) < limit and all(c == 10 or 32 <= c <= 126 for c in code)
    ns = {}
    exec(compile(code, name, 'exec'), ns)
    return ns


def classical(wav):
    w = np.hanning(128)
    i = np.arange(0, len(wav)+128, 32)[:, None]+np.arange(128)
    z = np.fft.rfft(np.pad(wav, 128)[i]*w)
    power = abs(z)**2
    # Exponential noise periodogram: estimate its mean from the lower quintile.
    noise = np.quantile(power[4:-4], .2, axis=0)/-np.log(.8)
    smooth = np.pad(power, ((2, 2), (0, 0)), mode='edge')
    smoothed = np.lib.stride_tricks.sliding_window_view(smooth, 5, axis=0).mean(-1)
    signal = np.maximum(smoothed-noise, 0)
    wiener = signal/(signal+noise+1e-12)
    subtract = np.sqrt(np.maximum(1-noise/(power+1e-12), 0))
    for gain in (wiener, subtract):
        y = np.zeros(len(wav)+256)
        np.add.at(y, i, np.fft.irfft(z*gain)*w)
        yield y[128:-128]/1.48828125


def metrics(x, y):
    assert x.shape == y.shape and np.isfinite(y).all()
    snr = 10*np.log10((x@x)/np.sum((x-y)**2))
    x, y = x-x.mean(), y-y.mean()
    projection = x*((x@y)/(x@x))
    return snr, 10*np.log10((projection@projection)/np.sum((projection-y)**2))


def audio():
    denoise = load('audio_denoise_tiny.py', 900)['denoise']
    scores = np.array([[metrics(x, y) for y in (z, *classical(z), denoise(z))]
                       for x, z in speech(test=True)])
    assert scores.shape == (300, 4, 2) and np.allclose(scores[:, 0, 0], 5)
    scores[:, :, 0] -= scores[:, :1, 0].copy()
    print('Input SNR 5 dB, test noise seed 20261229')
    for name, (gain, sdr) in zip(('input', 'Wiener', 'subtraction', 'neural'), scores.mean(0)):
        print(f'FSDD n={len(scores)} {name}: SNR gain {gain:.6f} dB, SI-SDR {sdr:.6f} dB')
    assert (scores.mean(0)[-1] > scores.mean(0)[:-1]).all()


if __name__ == '__main__':
    audio()
