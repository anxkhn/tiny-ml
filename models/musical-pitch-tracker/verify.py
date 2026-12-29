import numpy as np

from data import HERE


def load(name, limit):
    code = (HERE/name).read_bytes()
    print(f'{name}: {len(code)} bytes')
    assert len(code) < limit and all(c == 10 or 32 <= c <= 126 for c in code)
    ns = {}
    exec(compile(code, name, 'exec'), ns)
    return ns


from tones import tone
from collections import Counter

def baselines(wav):
    # Interpolate each peak, with a search range covering the benchmark.
    def peak(x, lo, hi):
        i = lo+x[lo:hi].argmax()
        a, b, c = x[i-1:i+2]
        return i+np.clip(.5*(a-c)/(a-2*b+c), -.5, .5)
    spectrum = abs(np.fft.rfft(wav*np.hanning(len(wav)), 8192))
    corr = np.fft.irfft(abs(np.fft.rfft(wav-wav.mean(), 8192))**2)
    hz = [8000/peak(corr, 8, 65), peak(spectrum, 128, 1040)*8000/8192]
    return 69+12*np.log2(np.array(hz)/440)


def music():
    ns = load('pitch_tracker_tiny.py', 800)
    exact, raw, groups = [], [], []
    errors = Counter()
    for i in range(1000):
        wav, midi, missing, snr = tone(i, test=True)
        estimate = ns['pitch'](wav)
        assert ns['predict_midi'](wav) == round(estimate)
        errors[round(estimate) - round(midi)] += 1
        guesses = np.r_[estimate, baselines(wav)]
        exact.append(np.rint(guesses) == round(midi))
        raw.append(abs(guesses-midi) <= .5)
        groups.append([True, missing, snr < 0, missing and snr < 0])
    print('Signed semitone errors:', sorted(errors.items()))
    print('Pitch: neural / autocorrelation / FFT')
    for name, mask in zip(('all', 'missing', 'negative SNR', 'both'), np.array(groups).T):
        acc, rpa = [np.array(a)[mask].mean(0) for a in (exact, raw)]
        exact_text, raw_text = [' / '.join(f'{v:.2%}' for v in row) for row in (acc, rpa)]
        print(f'{name} n={mask.sum()}: exact {exact_text}, within 50 cents {raw_text}')
        assert (acc[0] > acc[1:]).all() and (rpa[0] > rpa[1:]).all()
    assert np.mean(exact, axis=0)[0] >= .95


if __name__ == '__main__':
    music()
