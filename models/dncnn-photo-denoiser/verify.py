"""Full frame, full-range Pillow L. Per-image oracle filter scores."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter
from train_srcnn import DATA, HERE, download, gray


def benchmarks():
    jobs = []
    for count in (5, 14):
        for i in range(1, count+1):
            name = f'Set{count}/image_SRF_2/img_{i:03}_SRF_2_HR.png'
            jobs.append((DATA / name, 'https://raw.githubusercontent.com/jbhuang0604/SelfExSR/master/data/' + name))
    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(download, jobs))


def scorer(x):
    # Wang SSIM: Gaussian 11x11, population moments, valid centers.
    def g(a):
        return gaussian_filter(a, 1.5, radius=5)[5:-5, 5:-5]
    u = g(x)
    v = g(x*x)-u*u

    def score(y):
        y = np.asarray(y, dtype=float)
        psnr = 10*np.log10(255**2 / np.mean((x-y)**2))
        m = g(y)
        a = (2*u*m+2.55**2)/(u*u+m*m+2.55**2)
        b = (2*(g(x*y)-u*m)+7.65**2)/(v+g(y*y)-m*m+7.65**2)
        return psnr, np.mean(a*b)
    return score


def evaluate(path, noise):
    import dncnn_tiny
    im = gray(path)
    x = im.astype(float)
    score = scorer(x)
    y = x + noise

    def best(outputs):
        return np.max([score(z.clip(0, 255)) for z in outputs], axis=0)

    def wiener(k):
        mu = uniform_filter(y, k)
        var = uniform_filter(y*y, k)-mu*mu
        return mu + (y-mu)*(1-625/np.maximum(var, 625))

    return np.array([score(y), best(gaussian_filter(y, s/10) for s in range(4, 31)),
                     best(median_filter(y, k) for k in (3, 5, 7, 9)),
                     best(wiener(k) for k in range(3, 16, 2)), score(dncnn_tiny.predict(y))])


def display(name, scores):
    print(f'{name:12}', ' '.join(f'{p:7.3f}/{s:.5f}' for p, s in scores))


def main():
    for model, scale in [('dncnn_tiny', 1)]:
        data = (HERE / (model+'.py')).read_bytes()
        print(model, len(data), 'bytes')
        assert len(data) < 1000 and all(b == 10 or 32 <= b <= 126 for b in data)
        for shape in [(1, 1), (1, 7), (5, 1), (13, 17)]:
            out = __import__(model).predict(np.zeros(shape, 'u1'))
            assert out.shape == tuple(scale*i for i in shape) and np.all(np.isfinite(out))
    print('ASCII + LF and shape checks passed. PSNR (dB)/SSIM. AWGN sigma=25, seed=42.')
    print('Oracle maxima per image and metric: Gaussian 0.4:0.1:3, median 3:2:9, Wiener 3:2:15.')
    print(' '*12, ' '.join(f'{s:15}' for s in ['Noisy', 'Gaussian', 'Median', 'Wiener', 'DnCNN']))
    paths = benchmarks()
    rng = np.random.default_rng(42)
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(evaluate, paths, (rng.normal(0, 25, gray(p).shape) for p in paths)))
    for path, row in zip(paths, rows):
        display(path.parent.parent.name+'/'+path.name[4:7], row)
    for label, part in [('Set5', rows[:5]), ('Set14', rows[5:]), ('Overall', rows)]:
        mean = np.mean(part, axis=0)
        display(label, mean)
        assert np.all(mean[-1] > mean[:-1])


if __name__ == '__main__':
    main()
