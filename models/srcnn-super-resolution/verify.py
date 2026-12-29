"""Full frame, full-range Pillow L. Per-image oracle filter scores."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from train_srcnn import DATA, HERE, download, gray, down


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


def evaluate(path):
    import srcnn_tiny
    im = gray(path)
    x = im.astype(float)
    score = scorer(x)
    lr = down(im)
    cubic = np.asarray(Image.fromarray(lr).resize(im.shape[::-1], Image.Resampling.BICUBIC))
    return np.array([score(cubic.clip(0, 255)), score(srcnn_tiny.predict(lr))])


def display(name, scores):
    print(f'{name:12}', ' '.join(f'{p:7.3f}/{s:.5f}' for p, s in scores))


def main():
    for model, scale in [('srcnn_tiny', 2)]:
        data = (HERE / (model+'.py')).read_bytes()
        print(model, len(data), 'bytes')
        assert len(data) < 1000 and all(b == 10 or 32 <= b <= 126 for b in data)
        for shape in [(1, 1), (1, 7), (5, 1), (13, 17)]:
            out = __import__(model).predict(np.zeros(shape, 'u1'))
            assert out.shape == tuple(scale*i for i in shape) and np.all(np.isfinite(out))
    print('ASCII + LF and shape checks passed. PSNR (dB)/SSIM.')
    print(' '*12, ' '.join(f'{s:15}' for s in ['Bicubic', 'SRCNN']))
    paths = benchmarks()
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(evaluate, paths))
    for path, row in zip(paths, rows):
        display(path.parent.parent.name+'/'+path.name[4:7], row)
    for label, part in [('Set5', rows[:5]), ('Set14', rows[5:]), ('Overall', rows)]:
        mean = np.mean(part, axis=0)
        display(label, mean)
        assert np.all(mean[1] > mean[0])
    gains = np.stack(rows)[:, 1]-np.stack(rows)[:, 0]
    print('SR mean gain: %.4f dB / %.6f' % tuple(gains.mean(axis=0)))
    print('SR wins (PSNR, SSIM, both):', *(gains > 0).sum(axis=0), (gains > 0).all(axis=1).sum())


if __name__ == '__main__':
    main()
