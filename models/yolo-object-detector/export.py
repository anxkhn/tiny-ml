import base64
import numpy as np
import torch as T
from data import ROOT, scenes

from train_yolo import layers, scales, forward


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


def confidence():
    # Fit temperature and class intercepts on reserved training digits only.
    x, y = map(T.tensor, scenes(2000, validation=True))
    pos = y[..., 0] > 0
    u = x[:, 4:60, 4:60].unfold(1, 24, 16).unfold(2, 24, 16)[pos]
    z = T.cat([forward(a, True).detach() for a in u.split(256)])[:, 5:]
    g = y[pos][:, 5].long()
    b = T.zeros(10, requires_grad=True)
    s = T.ones(1, requires_grad=True)
    opt = T.optim.LBFGS([b, s], max_iter=50)

    def closure():
        opt.zero_grad()
        loss = T.nn.functional.cross_entropy(z * s + b, g)
        loss.backward()
        return loss

    opt.step(closure)
    return f"{s.item():.3f}*z[5:]+{[round(v, 3) for v in b.tolist()]}"


def yolo():
    layers.load_state_dict(T.load(ROOT / "calibrated.pt", weights_only=True))
    ns = save(
        "yolo",
        """import numpy as n,base64
def grid(x):
 a=n.frombuffer(base64.b85decode('@DATA@'),'u1')
 a=n.stack((a>>4,a%16),1).astype('f').ravel()-8
 x=x[None,4:60,4:60]
 for i,(c,s) in enumerate(zip((8,12,16,15),(8,10,12,10))):
  k=2+(i<3);d=4 if i==3 else 1;l=c*(1+len(x)*k*k)
  w=a[:l].reshape(c,-1)/s;a=a[l:]
  z=n.lib.stride_tricks.sliding_window_view(x,(k,k),(1,2))[:,::d,::d]
  x=n.einsum('ahwij,baij->bhw',z,w[:,:-1].reshape(c,-1,k,k))+w[:,-1,None,None]
  if i<3:x=x.clip(0)
  if i<2:
   m=len(x[0])//2;x=x[:,:2*m,:2*m].reshape(c,m,2,m,2).max((2,4))
 x[1:5]*=10/32
 return x.transpose(1,2,0)
def detect(x):
 r=[]
 for i,z in enumerate(grid(x).reshape(9,15)):
  o,u,v,w,h=z[:5];a=@CONF@;p=n.exp(a-a.max())
  r.append((1/(1+n.exp(-o))/sum(p),16*(i%3+1)+4*u,16*(i//3+1)+4*v,max(1,12+4*w),max(1,16+4*h),p.argmax()))
 b=[]
 for t in sorted(r,reverse=True):
  s,x,y,w,h,c=t
  if s>.001 and all(max(0,min(w,W,(w+W)/2-abs(x-X)))*max(0,min(h,H,(h+H)/2-abs(y-Y)))<(w*h+W*H)*.27 for _,X,Y,W,H,C in b):b.append(t)
 return b
""".replace("@CONF@", confidence()),
        pack(layers, 4, scales),
    )
    x = scenes(8)[0]
    patches = (
        T.tensor(x)[:, 4:60, 4:60]
        .unfold(1, 24, 16)
        .unfold(2, 24, 16)
        .reshape(-1, 24, 24)
    )
    expected = forward(patches, True).detach().reshape(-1, 3, 3, 15)
    expected[..., 1:5] *= 10 / 32
    np.testing.assert_allclose([ns["grid"](a) for a in x], expected, atol=0.0001)


if __name__ == "__main__":
    yolo()
