import base64
import torch as t
import torch.nn.functional as F
import numpy as np
from data import HERE, mnist

SOURCE = '''import numpy as n,base64
W=n.unpackbits(n.frombuffer(base64.b85decode('%s'),'B'))[:9612].reshape(-1,3)@[4,2,1]-4
def predict(x):
 i=0
 def w(a,b,s=8):
  nonlocal i
  i+=a*b
  return W[i-a*b:i].reshape(a,b)/s
 def l(x):return (x-x.mean(-1,keepdims=True))/(x.var(-1,keepdims=True)+1e-5)**.5
 x=n.asarray(x).reshape(-1,4,7,4,7).transpose(0,1,3,2,4).reshape(-1,16,49)/255@w(49,12,16)+w(16,12)
 for _ in range(2):
  q,k,v=(x@w(12,36)).reshape(-1,16,3,3,4).transpose(2,0,3,1,4)
  a=n.exp(q@k.swapaxes(2,3)/2)
  x=l(x+(a/a.sum(-1,keepdims=True)@v).transpose(0,2,1,3).reshape(x.shape)@w(12,12))
  x=l(x+n.maximum(x@w(12,24),0)@w(24,12))
 return (x.mean(1)@w(12,10,2)).argmax(1)
'''


def forward(x, weights):
    p, pos, *blocks, head = weights
    x = x @ p + pos
    for qkv, out, up, down in (blocks[:4], blocks[4:]):
        q, k, v = (x @ qkv).reshape(-1, 16, 3, 3, 4).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)
        x = F.layer_norm(x + a.transpose(1, 2).reshape_as(x) @ out, (12,))
        x = F.layer_norm(x + F.relu(x @ up) @ down, (12,))
    return x.mean(1) @ head


def train():
    t.manual_seed(41)
    t.set_num_threads(3)
    images, labels = mnist('train')
    x = t.tensor(images).reshape(-1, 4, 7, 4, 7).transpose(2, 3).reshape(-1, 16, 49).float()/255
    y = t.tensor(labels, dtype=t.long)
    shapes = [(49,12),(16,12)] + [(12,36),(12,12),(12,24),(24,12)]*2 + [(12,10)]
    scales = [16]+[8]*9+[2]
    params = [t.nn.Parameter(t.randn(a,b)*.6/a**.5) for a,b in shapes]
    opt = t.optim.AdamW(params, lr=.008)
    for epoch in range(40):
        mix = min(1, max(0,(epoch-12)/14))
        opt.param_groups[0]['lr'] = .008 if epoch < 26 else .004*.8**(epoch-26)
        correct = 0
        for idx in t.randperm(len(x)).split(512):
            weights = []
            for p,s in zip(params,scales):
                q = (p.detach()*s).round().clamp(-4,3)/s
                weights.append(p + mix*(q-p.detach()))
            logits = forward(x[idx], weights)
            loss = F.cross_entropy(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            correct += (logits.detach().argmax(1)==y[idx]).sum().item()
        print(epoch, correct/len(x), flush=True)
        if mix == 1:
            codes = np.concatenate([(p.detach().numpy()*s).round().clip(-4,3).flatten()+4 for p,s in zip(params,scales)]).astype('u1')
            packed = np.packbits(codes[:,None] >> [2,1,0] & 1)
            (HERE/'vit_tiny.py').write_text(SOURCE % base64.b85encode(packed).decode())


if __name__ == '__main__':
    train()
