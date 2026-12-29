"""BloodMNIST research benchmark only. Select quantized checkpoints on validation."""

import base64
import hashlib
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/bloodmnist/bloodmnist.npz"
LAYERS = [(8, 1, 1), (10, 3, 2), (14, 2, 2), (12, 3, 1), (8, 1, 1)]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def dataset():
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://zenodo.org/records/10519652/files/bloodmnist.npz", DATA
        )
    if hashlib.md5(DATA.read_bytes()).hexdigest() != "7053d0359d879ad8a5505303e11de1dc":
        raise ValueError(DATA)
    return np.load(DATA)


class Layer(nn.Conv2d):
    mix = 0

    def __init__(self, inputs, outputs, kernel, pool):
        super().__init__(inputs, outputs, kernel, bias=False)
        self.bn = nn.BatchNorm2d(outputs)
        self.pool = pool

    def grid(self):
        w = self.weight.detach()
        step = w.square().mean((1, 2, 3), keepdim=True).sqrt() * 0.65
        return (w / step).round().clamp(-4, 3), step

    def forward(self, x):
        w = self.weight
        if self.mix:
            q, step = self.grid()
            w = w + self.mix * (q * step - w.detach())
        x = self.bn(F.conv2d(x, w))
        if self.pool == 2:
            x = F.max_pool2d(x, 2)
        return x


def export(model):
    params, weights = [], []
    for layer in model:
        if isinstance(layer, Layer):
            q, step = layer.grid()
            bn = layer.bn
            gain = bn.weight / (bn.running_var + bn.eps).sqrt()
            params.extend([step.flatten() * gain, bn.bias - bn.running_mean * gain])
            weights.append(q.flatten())
    raw = torch.cat(params).detach().cpu().numpy().astype("<f2").tobytes()
    q = torch.cat(weights).cpu().numpy().astype("u1") + 4
    raw += np.packbits(q[:, None] >> np.arange(2, -1, -1) & 1).tobytes()
    blob = base64.b85encode(raw).decode()
    n = sum(a for a, _, _ in LAYERS) * 2
    return f"""import numpy as n,base64
def predict(x):
 b=base64.b85decode('{blob}')
 a=n.frombuffer(b,'<e',{n}).astype('f');w=n.unpackbits(n.frombuffer(b,'B',offset={2 * n})).reshape(-1,3)@[4,2,1]-4
 def f(x):
  i=j=0
  for c,k,p in{str(LAYERS).replace(" ", "")}:
   l=j+c*x.shape[1]*k*k
   x=n.lib.stride_tricks.sliding_window_view(x,(k,k),(2,3))
   x=n.einsum('bihwkl,oikl->bohw',x,w[j:l].reshape(c,-1,k,k).astype('f'),optimize=True)*a[i:i+c,None,None]+a[i+c:i+c*2,None,None]
   i+=2*c;j=l
   if p==2:x=x.reshape(len(x),c,len(x[0,0])//2,2,-1,2).max((3,5))
   if j<len(w):x=x.clip(0)
  return x.mean((2,3))
 x=(x.astype('f').transpose(0,3,1,2)-160)/64
 return sum(f(n.rot90(y,r,(2,3)))for y in(x,x[:,:,::-1])for r in range(4)).argmax(1)
"""


def train():
    torch.manual_seed(47)
    torch.set_num_threads(4)
    data = dataset()

    def split(key):
        x = torch.tensor(data[key + "_images"], device=DEVICE).permute(0, 3, 1, 2)
        return (x.float() - 160) / 64, torch.tensor(
            data[key + "_labels"], device=DEVICE
        ).long().flatten()

    x, y = split("train")
    v, t = split("val")
    assert len(x) == 11959 and len(v) == 1712
    model = nn.Sequential()
    inputs = 3
    for c, k, p in LAYERS:
        model.append(Layer(inputs, c, k, p))
        model.append(nn.ReLU())
        inputs = c
    model = model[:-1].to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.012)
    epochs = 85
    best = 0
    start = time.time()
    for e in range(epochs):
        Layer.mix = min(1, max(0, (e - 16) / 24))
        opt.param_groups[0]["lr"] = 0.0003 + 0.012 * min(1, (epochs - e) / 45) ** 1.5
        model.train()
        for ids in torch.randperm(len(x), device=DEVICE).split(256):
            z = x[ids]
            for d in (2, 3):
                z = torch.where(
                    torch.rand(len(z), 1, 1, 1, device=DEVICE) < 0.5, z, z.flip(d)
                )
            if torch.rand(()) < 0.5:
                z = z.transpose(2, 3)
            z = z + torch.randn(len(z), 3, 1, 1, device=DEVICE) * 0.035
            loss = F.cross_entropy(model(z).mean((2, 3)), y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = sum(
                model(u.rot90(r, (2, 3))).mean((2, 3))
                for u in (v, v.flip(2))
                for r in range(4 if e >= 40 else 1)
            )
            score = (logits.argmax(1) == t).float().mean().item()
            if Layer.mix == 1 and score > best:
                best = score
                source = export(model)
                assert len(source) < 2500
                (HERE / "bloodmnist_tiny.py").write_text(source)
            print(e, round(time.time() - start, 1), round(score, 5), best, flush=True)


if __name__ == "__main__":
    train()
