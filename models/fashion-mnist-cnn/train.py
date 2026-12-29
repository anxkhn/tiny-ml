"""Train on a fixed 54k split and export the best quantized checkpoint.

Run with Python, NumPy and PyTorch. Only verify.py uses the official test set.
The exported predict(X) accepts raw 0..255 pixels with shape (28,28) or
(N,28,28), returning a class index or an array of indices, respectively.
"""
import base64
import gzip
import hashlib
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data/fashion_mnist'
URL = 'https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/'
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
LAYERS = [(1, 16, 3, 2), (16, 16, 3, 1), (16, 24, 2, 2),
          (24, 24, 2, 1), (24, 32, 2, 1), (32, 10, 3, 1)]
EPOCHS = 60
BATCH = 512


def read(name, digest, offset):
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / (name + '-ubyte.gz')
    if not path.exists():
        urllib.request.urlretrieve(URL + path.name, path)
    raw = path.read_bytes()
    if hashlib.md5(raw).hexdigest() != digest:
        raise ValueError(path)
    return torch.from_numpy(np.frombuffer(gzip.decompress(raw), 'u1', offset=offset).copy())


def split():
    x = read('train-images-idx3', '8d4fb7e6c68d591d4c3dfef9ec88bf0d', 16)
    y = read('train-labels-idx1', '25c81989df183df01b3e8a0aad5dffbe', 8)
    order = torch.randperm(60000, generator=torch.Generator().manual_seed(42))
    x = x.reshape(60000, 1, 28, 28)[order].float().to(DEVICE) / 255
    y = y[order].long().to(DEVICE)
    return x[:54000], y[:54000], x[54000:], y[54000:]


class Block(nn.Module):
    def __init__(self, inputs, outputs, kernel, pool):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(outputs, inputs, kernel, kernel) * .1)
        self.bn = nn.BatchNorm2d(outputs) if outputs != 10 else None
        self.pool = pool
        self.mix = 0.

    def grid(self):
        # Each output filter gets a separate 3-bit grid. Its spacing is
        # absorbed into the batch-normalization scale at export.
        w = self.weight
        step = w.detach().square().mean((1, 2, 3), keepdim=True).sqrt() * .65
        return (w / step).round().clamp(-4, 3), step

    def forward(self, x):
        w = self.weight
        if self.mix:
            q, step = self.grid()
            # Interpolate towards hard rounding with a straight-through gradient.
            w = w + self.mix * (q * step - w).detach()
        x = F.conv2d(x, w)
        if self.bn is None:
            return x.flatten(1)
        if self.pool == 2:
            x = F.max_pool2d(x, 2)
        return self.bn(x).relu()


def train():
    torch.manual_seed(17)
    x, y, vx, vy = split()
    model = nn.Sequential(*(Block(*args) for args in LAYERS)).to(DEVICE)
    model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    best = 0
    for epoch in range(EPOCHS):
        start = time.time()
        model.train()
        mix = min(1., max(0., (epoch - 24) / 18))
        for layer in model:
            layer.mix = mix
        order = torch.randperm(len(y), device=DEVICE)
        for i, ids in enumerate(order.split(BATCH)):
            t = epoch + i * BATCH / len(y)
            lr = .004 * min(.2 + t / 3, 1.) * (.502 + .498 * math.cos(math.pi*t/EPOCHS))
            opt.param_groups[0]['lr'] = lr
            a = x[ids]
            a = torch.where(torch.rand(len(ids), 1, 1, 1, device=DEVICE) < .5, a.flip(3), a)
            if epoch < EPOCHS - 3:
                a = torch.cat([part.roll(torch.randint(-1, 2, (2,)).tolist(), (2, 3))
                               for part in a.chunk(4)])
            out = model(a)
            loss = F.cross_entropy(out, y[ids], label_smoothing=.03)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            if mix == 1:
                # Rounding can shift entire feature maps. Recompute the moments
                # on unaugmented training data with the current integer filters.
                for layer in model:
                    if layer.bn is not None:
                        layer.bn.reset_running_stats()
                        layer.bn.momentum = None
                for batch in x[:8192].split(BATCH):
                    model(batch)
            model.eval()
            scores = torch.cat([model(v) + model(v.flip(3)) for v in vx.split(BATCH)])
            hits = (scores.argmax(1) == vy).sum().item()
            if mix == 1 and hits > best:
                best = hits
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(epoch + 1, mix, hits, f'{hits/60:.3f}%', round(time.time()-start, 2), flush=True)
    return state


def pack(values):
    """Single-integer ANS. Give every weight at least one slot out of 64."""
    counts = np.bincount(values, minlength=8)
    freq = np.maximum(1, np.rint(counts * 64 / values.size).astype(int))
    while freq.sum() != 64:
        delta = np.sign(64 - freq.sum())
        error = delta * (counts * 64 / values.size - freq)
        if delta < 0:
            error[freq == 1] = -np.inf
        freq[error.argmax()] += delta
    table = ''.join(str(i)*n for i, n in enumerate(freq))
    start = (freq.cumsum() - freq).tolist()
    freq = freq.tolist()
    state = 64
    for symbol in values[::-1].tolist():
        high, low = divmod(state, freq[symbol])
        state = 64 * high + start[symbol] + low
    return table, state.to_bytes((state.bit_length()+7)//8, 'little')


# Store filters in window order (input channel, row, column, output).
# Pool before applying the folded affine map: its scale can be negative.
SOURCE = '''import numpy as n,base64
d=base64.b85decode(b'PAYLOAD')
a=n.frombuffer(d,'<e',COUNT).astype('f')
s='TABLE'
z=int.from_bytes(d[OFFSET:],'little')
w=[]
while z>64:
 z,i=divmod(z,64);k=s[i];w.append(int(k)-4);z=z*s.count(k)+i-s.index(k)
w=n.array(w,'f')
def predict(X):
 X=n.asarray(X)
 if X.ndim==2:return predict(X[None])[0]
 if len(X)>128:return n.concatenate([predict(i) for i in n.array_split(X,len(X)//128+1)])
 return (f(X)+sum(f(n.roll(X,d,a)) for a in (1,2) for d in (-1,1))).argmax(1)
def f(X):
 x=X.astype('f')/255
 x=n.concatenate([x,x[:,:,::-1]])[:,:,:,None]
 i=j=0
 for c,k,p in SHAPES:
  b,h,_,r=x.shape
  h+=1-k
  t=r*k*k
  x=(n.lib.stride_tricks.sliding_window_view(x,(k,k),(1,2)).reshape(-1,t)@w[i:i+t*c].reshape(t,c)).reshape(b,h,h,c)
  if p>1:x=x.reshape(b,h//2,2,h//2,2,c).max((2,4))
  x=x*a[j:j+c]+a[j+c:j+2*c]
  if c!=10:x=x.clip(0)
  i+=t*c;j+=2*c
 return x.reshape(2,-1,10).sum(0)
'''


@torch.no_grad()
def export(state):
    model = nn.Sequential(*(Block(*args) for args in LAYERS))
    model.load_state_dict(state)
    model.eval()
    weights, affine = [], []
    for block in model:
        block.mix = 1.
        q, step = block.grid()
        weights.append(q.permute(1, 2, 3, 0).flatten().numpy())
        bn = block.bn
        scale = step.flatten()
        bias = torch.zeros_like(scale)
        if bn is not None:
            gain = bn.weight / (bn.running_var + bn.eps).sqrt()
            bias = bn.bias - gain * bn.running_mean
            scale = scale * gain
        affine.extend([scale.numpy(), bias.numpy()])
    values = np.concatenate(weights).astype(int) + 4
    table, packed = pack(values)
    header = np.concatenate(affine).astype('<f2').tobytes()
    data = header + packed
    text = base64.b85encode(data).decode()
    shapes = str([args[1:] for args in LAYERS]).replace(' ', '')
    src = (SOURCE.replace('COUNT', str(len(header)//2)).replace('OFFSET', str(len(header)))
           .replace('TABLE', table).replace('SHAPES', shapes).replace('PAYLOAD', text))
    print('packed bytes', len(data), 'base85 bytes', len(text), 'source bytes', len(src))
    assert len(src) < 8000
    namespace = {}
    exec(src, namespace)
    np.testing.assert_array_equal(namespace['w'], values - 4)
    predict = namespace['predict']
    _, _, vx, vy = split()
    images = (vx.cpu().numpy()[:, 0]*255).round().astype('u1')
    v = vx[:128].cpu()
    reference = (model(v) + model(v.flip(3))).argmax(1).numpy()
    assert (namespace['f'](images[:128]).argmax(1) == reference).mean() > .98
    pred = predict(images)
    assert all(predict(im) == label for im, label in zip(images[:20], pred))
    hits = (pred == vy.cpu().numpy()).sum()
    print(f'Export validation: {hits}/6000 = {hits/60:.3f}%')
    (HERE / 'fashion_tiny.py').write_text(src, encoding='ascii')


if __name__ == '__main__':
    export(train())
