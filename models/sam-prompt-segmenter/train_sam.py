import base64
import numpy as np
import torch as t
from data import HERE,mnist
from scenes import scenes

SOURCE = '''import numpy as n,base64
def segment(img,click):
 x=n.asarray(img)/255
 z=n.dstack((x,abs(x-x[tuple(click)]),n.linalg.norm(n.indices(x.shape[:2]).T.swapaxes(0,1)-click,axis=2)/28))
 w=n.frombuffer(base64.b85decode('%s'),'b')/16
 return n.maximum(z@w[:112].reshape(16,7).T+w[112:128],0)@w[128:-1]+w[-1]>0
'''


def train():
    t.manual_seed(8)
    t.set_num_threads(2)
    rng = np.random.default_rng(8)
    rows = []
    for image,masks,clicks,_ in scenes(mnist('train')[0],3000,12):
        j = rng.integers(len(masks))
        click = clicks[j]
        # Balance target strokes, other strokes and background.
        for m in (masks[j],masks.any(0)&~masks[j],~masks.any(0)):
            pixels = rng.choice(np.argwhere(m),48)
            xy = tuple(pixels.T)
            rgb = image[xy]/255
            rows.append(np.c_[rgb,abs(rgb-image[click]/255),np.linalg.norm(pixels-click,axis=1)/28,masks[j][xy]])
    data = t.tensor(np.vstack(rows),dtype=t.float32)
    model = t.nn.Sequential(t.nn.Linear(7,16),t.nn.ReLU(),t.nn.Linear(16,1))
    opt = t.optim.Adam(model.parameters(),lr=.025)
    for _ in range(8):
        for idx in t.randperm(len(data)).split(1024):
            batch = data[idx]
            loss = t.nn.functional.binary_cross_entropy_with_logits(model(batch[:,:7])[:,0],batch[:,7])
            opt.zero_grad()
            loss.backward()
            opt.step()
    weights = t.cat([p.detach().flatten() for p in model.parameters()])
    packed = (weights*16).round().clamp(-128,127).char().numpy()
    (HERE/'sam_prompt_tiny.py').write_text(SOURCE % base64.b85encode(packed).decode())


if __name__ == '__main__':
    train()
