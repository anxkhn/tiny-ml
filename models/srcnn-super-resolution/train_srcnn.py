"""Train one subpixel predictor, sharing its weights across four reflections."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import json
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data' / 'sr_bench'


def download(pair):
    path, url = pair
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = urlopen(url, timeout=60).read()
        path.write_bytes(data)
    return path


def photos():
    path = DATA / 'train'
    index = download((DATA / 'bsds.json', 'https://api.github.com/repos/BIDS/BSDS500/git/trees/master?recursive=1'))
    names = [x['path'] for x in json.loads(index.read_text())['tree']
             if '/images/train/' in x['path'] and x['path'].endswith('.jpg')][:100]
    assert len(names) == 100
    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(download, [(path / Path(n).name, 'https://raw.githubusercontent.com/BIDS/BSDS500/master/' + n) for n in names]))


def gray(path):
    return np.array(Image.open(path).convert('L'), dtype=np.float32)


def down(x):
    h, w = x.shape
    return np.array(Image.fromarray(x).resize((w//2, h//2), Image.Resampling.BICUBIC)).clip(0, 255)


def train(denoise=False):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    patches, labels = [], []
    for path in photos():
        im = gray(path)[:320, :320]
        x = im if denoise else down(im)
        y = im if denoise else im[::2, ::2]
        i, j = rng.integers(2, len(x)-2, (2, 10000))
        patches.append(np.lib.stride_tricks.sliding_window_view(x, (5, 5))[i-2, j-2])
        labels.append(y[i, j])
    X = torch.tensor(np.concatenate(patches)).reshape(-1, 25)/25
    Y = torch.tensor(np.concatenate(labels))/25
    n = 13 if denoise else 11
    net = nn.Sequential(nn.Linear(25, n, bias=denoise), nn.ReLU(),
                        nn.Linear(n, n, bias=denoise), nn.ReLU(), nn.Linear(n, 1, bias=False))
    opt = torch.optim.Adam(net.parameters(), lr=.004)
    scale = 48
    for step in range(18000):
        if step in (12000, 16000):
            opt.param_groups[0]['lr'] *= .25
        idx = torch.randint(len(X), (1024,))
        x = X[idx]
        if denoise:
            x = x + torch.randn_like(x)
        c = x[:, 12]
        z = x - c[:, None]
        for layer in net:
            if step >= 14000 and isinstance(layer, nn.Linear):
                def quant(w):
                    return w + ((w*scale).round()/scale-w).detach() if w is not None else None
                z = nn.functional.linear(z, quant(layer.weight), quant(layer.bias))
            else:
                z = layer(z)
        loss = ((c + z[:, 0] - Y[idx])**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p in net.parameters():
                p.clamp_(-47/scale, 47/scale)
    weights = np.concatenate([p.detach().numpy().T.flatten() for p in net.parameters()])
    return repr((weights*scale+79).round().astype('u1').tobytes())


if __name__ == '__main__':
    code = '''import numpy as n
def predict(x):
 w=n.frombuffer(WEIGHTS,'B').astype('f')-79
 a,b,c=n.split(w,[275,396])
 x=n.asarray(x,'f');h,l=x.shape
 y=n.empty((2*h,2*l),'f')
 p=n.lib.stride_tricks.sliding_window_view(n.pad(x,2,'symmetric'),(5,5))
 for i in range(2):
  for j in range(2):
   z=p[:,:,::1-2*i,::1-2*j].reshape(-1,25)-x.reshape(-1,1)
   for m in a,b:z=(z@m.reshape(-1,11)).clip(0)
   y[i::2,j::2]=x+(z@c).reshape(x.shape)/48**3
 return y.clip(0,255)
'''
    (HERE/'srcnn_tiny.py').write_text(code.replace('WEIGHTS', train()))
