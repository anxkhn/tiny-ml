import base64
import numpy as np
import torch as T
from data import ROOT, documents
from train_unet import Segment


def pack(modules, bits, scale):
    values = []
    mid = 2 ** (bits - 1)
    for m, s in zip(modules, scale):
        w = m.weight.detach().numpy().reshape(m.out_channels, -1)
        b = m.bias.detach().numpy()[:, None]
        values.extend(np.c_[w, b].ravel() * s)
    q = np.clip(np.rint(values) + mid, 0, 2 * mid - 1).astype("u1")
    bits = np.unpackbits(q[:, None], axis=1)[:, -bits:]
    return base64.b85encode(np.packbits(bits)).decode()


def save(name, code, weights):
    path = ROOT / (name + "_tiny.py")
    path.write_text(code.replace("@DATA@", weights), encoding="ascii")
    ns = {}
    exec(path.read_text(), ns)
    print(name, path.stat().st_size)
    return ns


def unet():
    model = Segment(True)
    model.load_state_dict(T.load(ROOT / "document.pt", weights_only=True))
    ns = save(
        "unet",
        """import numpy as n,base64
def mask(x):
 a=n.unpackbits(n.frombuffer(base64.b85decode('@DATA@'),'u1'))[:4625].reshape(-1,5)@[16,8,4,2,1]
 def f(x,k=3,c=4):
  nonlocal a
  l=c*(len(x)*k*k+1);w=(a[:l].reshape(c,-1)-16)/16;a=a[l:];p=k//2
  z=n.lib.stride_tricks.sliding_window_view(n.pad(x,((0,0),(p,p),(p,p))),(k,k),(1,2))
  return (n.einsum('ahwij,baij->bhw',z,w[:,:-1].reshape(c,-1,k,k))+w[:,-1,None,None]).clip(0)
 def d(x):return f(x.reshape(4,len(x[0])//2,2,-1,2).mean((2,4)))
 def u(x,y):return f(n.r_[x.repeat(2,1).repeat(2,2),y])
 b=f(x[None]);c=d(b)
 return f(u(u(d(c),c),b),1,1)[0]>0
""",
        pack(model.layers, 5, [16] * 6),
    )
    x = documents(8)[0]
    np.testing.assert_array_equal([ns["mask"](a) for a in x], model(T.tensor(x)) > 0)


if __name__ == "__main__":
    unet()
