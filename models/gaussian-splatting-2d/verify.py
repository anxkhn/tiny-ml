from pathlib import Path
import numpy as np
from base64 import b85decode
from PIL import Image
from scipy.datasets import ascent
from scipy.ndimage import gaussian_filter
import inr_photo_tiny as siren
HERE = Path(__file__).resolve().parent
import gsplat_tiny as gs

def scores(x, y):
    # 11x11 Gaussian SSIM, valid pixels only.
    x, y = x.astype(float), y.astype(float)
    def g(a):
        return gaussian_filter(a, 1.5, radius=5)
    a, b = g(x), g(y)
    v = g(x*x) + g(y*y) - a*a - b*b
    s = (2*a*b+2.55**2)*(2*(g(x*y)-a*b)+7.65**2)
    s /= (a*a+b*b+2.55**2)*(v+7.65**2)
    return 10*np.log10(255**2/np.mean((x-y)**2)), s[5:-5, 5:-5].mean()




def check(module,limit):
    path = Path(module.__file__)
    raw = path.read_bytes()
    assert len(raw)<limit and all(b==10 or 32<=b<=126 for b in raw)
    print(path.name,len(raw),'bytes')


def photo():
    check(gs,1000)
    check(siren,500)
    payload = Path(gs.__file__).read_text().split("'")[1]
    params = np.frombuffer(b85decode(payload),'u1').reshape(-1,6)
    elongated = np.count_nonzero(abs(params[:,2].astype(int)-params[:,3])>=30)
    print(len(params),'splats,',elongated,'with axis ratio above 2')
    assert elongated>len(params)//2
    ref = ascent()
    full = gs.render(512,512)
    assert np.allclose(gs.render(128,128),full[::4,::4])
    assert gs.render(97,123).shape==(97,123)
    for n in (128,512):
        target = ref.reshape(n,512//n,n,512//n).mean((1,3))
        pred = gs.render(n,n)
        baseline = siren.render(n,n)
        p,s = scores(target,pred)
        a,b = scores(target,baseline)
        print(f'Ascent {n} splats {p:.8f} dB SSIM {s:.8f}, SIREN {a:.8f} dB SSIM {b:.8f}')
        assert p>a and s>b and (n!=128 or p>20)
    Image.fromarray(full.round().astype('uint8')).save(HERE/'gsplat_preview.png')


if __name__ == '__main__':
    photo()
