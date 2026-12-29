"""Fold batch normalization, then pack each layer's quantized convolution kernels."""

import base64
import sys

import numpy as np
import torch

from train import CONFIG, DEVICE, HERE, Layer, data, model


@torch.no_grad()
def calibrate(name, net):
    """Compare running statistics with fresh statistics from unaugmented training images."""
    torch.manual_seed(42)
    Layer.mix = 1
    net.to(DEVICE)
    x, _ = data(name, "train")
    v, y = data(name, "val")

    def score():
        net.eval()
        logits = 0
        if name == "eurosat":
            views = (z.rot90(i, (2, 3)) for z in (v, v.flip(2)) for i in range(4))
        else:
            views = (
                v.roll(d, (2, 3)) for d in [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]
            )
        for view in views:
            logits = logits + torch.cat([net(t).mean((2, 3)) for t in view.split(256)])
        return (logits.argmax(1) == y).sum().item()

    baseline = score()
    original = {k: v.clone() for k, v in net.state_dict().items()}
    net.train()
    for layer in net[::2]:
        layer.bn.reset_running_stats()
        layer.bn.momentum = None
    for ids in torch.randperm(len(x), device=DEVICE).split(256):
        net(x[ids])
    fresh = score()
    print(
        name,
        "validation correct before/after calibration:",
        baseline,
        fresh,
        "of",
        len(y),
    )
    if fresh <= baseline:
        net.load_state_dict(original)
    net.cpu()


def export(name):
    layers = CONFIG[name]
    state = torch.load(
        HERE.parents[1]
        / "data"
        / name
        / ("refined.pt" if name == "eurosat" else "best.pt"),
        map_location="cpu",
        weights_only=True,
    )
    params, weights = [], []
    net = model(name)
    net.load_state_dict(state)
    calibrate(name, net)
    for layer in net[::2]:
        q, step = layer.grid()
        bn = layer.bn
        gain = bn.weight.detach() / (bn.running_var + bn.eps).sqrt()
        params.extend(
            [step.flatten() * gain, bn.bias.detach() - bn.running_mean * gain]
        )
        weights.append(q.flatten())
    a = torch.cat(params).numpy().astype("<f2")
    q = (torch.cat(weights).numpy() + 4).astype("u1")
    assert len(q) % 8 == 0
    packed = np.packbits((q[:, None] >> [2, 1, 0]) & 1)
    blob = base64.b85encode(a.tobytes() + packed.tobytes()).decode()
    prep = '(x.astype("f")-128)/64'
    views = "sum(f(n.roll(x,(i,j),(1,2)))for i,j in [(0,0),(0,1),(0,-1),(1,0),(-1,0)])"
    end = "+(y>8)" if name == "sign_lang" else ""
    if name == "eurosat":
        prep = '(x.astype("f")-100)/40'
        views = "sum(f(n.rot90(z,r,(1,2)))for z in(x,x[:,::-1])for r in range(4))"
    src = f"""import numpy as n,base64
def predict(x):
 b=base64.b85decode('{blob}')
 a=n.frombuffer(b,'<e',{len(a)}).astype('f');w=(n.unpackbits(n.frombuffer(b,'B',offset={a.nbytes})).reshape(-1,3)@[4, 2, 1]-4).astype('f')
 def f(x):
  i=j=0
  x=x.reshape(len(x),*x.shape[1:3],-1)
  for c,k,p in{str(layers).replace(" ", "")}:
   l=j+x.shape[3]*k*k*c
   x=n.lib.stride_tricks.sliding_window_view(x,(k,k),(1,2))
   t=w[j:l].reshape(c,-1)
   x=(x.reshape(-1,t.shape[1])@t.T).reshape(*x.shape[:3],c)*a[i:i+c]+a[i+c:i+c*2]
   i+=2*c;j=l
   h=x.shape[1]//2
   if p>1:
    for d in(1,2):
     z=x.swapaxes(1,d);x=n.maximum(z[:,:2*h:2],z[:,1::2]).swapaxes(1,d)
   if j<len(w):x=x.clip(0)
  return x.mean((1,2))
 x={prep}
 y=({views}).argmax(1)
 return y{end}
"""
    path = HERE / (name + "_tiny.py")
    path.write_text(src, encoding="ascii")
    print(path.name, len(src))


if __name__ == "__main__":
    for name in sys.argv[1:] or CONFIG:
        export(name)
