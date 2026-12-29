import base64
import numpy as np
from PIL import Image
import torch as t
import torch.nn.functional as F
from data import SR,HERE

SOURCE = '''import numpy as n,base64
def transform(img):
 x=n.asarray(img,dtype=float)/255
 if x.ndim==3:x=x[...,:3]@[.299,.587,.114]
 y,u=n.indices(x.shape)
 h=n.sin(1.6*u+.9*y+n.sin(.16*y))
 z=n.stack(((x-x.mean())/(x.std()+.03),h))
 a=n.lib.stride_tricks.sliding_window_view(n.pad(z,((0,0),(1,1),(1,1)),'edge'),(3,3),axis=(1,2))
 w=n.frombuffer(base64.b85decode('%s'),'b')/64
 b=n.einsum('cyxij,kcij->yxk',a,w[:288].reshape(16,2,3,3))+w[288:304]
 return n.uint8(255/(1+n.exp(-n.maximum(b,0)@w[304:-3].reshape(3,16).T-w[-3:])))
'''


def grams(rgb):
    # Fixed color and rectified directional difference filters.
    matrices = []
    for _ in range(3):
        gray = rgb.mean(1,keepdim=True)
        dx = gray[:,:,:,1:] - gray[:,:,:,:-1]
        dy = gray[:,:,1:] - gray[:,:,:-1]
        d = 3*t.cat((F.pad(dx,(0,1)), F.pad(dy,(0,0,0,1))),1)
        f = t.cat((rgb,d.relu(),(-d).relu()),1).flatten(2)
        matrices.append(f @ f.transpose(1,2)/f.shape[-1])
        rgb = F.avg_pool2d(rgb,2)
    return t.stack(matrices,1)


def hatch(size):
    y,x = t.meshgrid(t.arange(size),t.arange(size),indexing='ij')
    return t.sin(1.6*x+.9*y+t.sin(.16*y))


def woodcut():
    # Carve a wavy tonal ramp into dark teal ink on warm paper.
    y,x = t.meshgrid(t.arange(192),t.arange(192),indexing='ij')
    tone = t.sin(.07*x+.9*t.sin(.06*y))+.5*t.cos(.11*y)
    paper = t.sigmoid(4*(tone+.52*hatch(192)))
    return t.tensor([.03,.16,.21])[:,None,None]+paper*t.tensor([.96,.68,.36])[:,None,None]


def train():
    t.manual_seed(4)
    t.set_num_threads(2)
    images = []
    for path in sorted((SR/'train').glob('*.jpg')):
        with Image.open(path) as img:
            images.append(np.asarray(img.convert('L').resize((192,192))))
    crops = t.tensor(np.stack(images)).reshape(-1,6,32,6,32).transpose(2,3).reshape(-1,1,32,32)/255
    net = t.nn.Sequential(t.nn.Conv2d(2,16,3,padding=1,padding_mode='replicate'),t.nn.ReLU(),t.nn.Conv2d(16,3,1),t.nn.Sigmoid())
    opt = t.optim.Adam(net.parameters(),lr=.012)
    target = grams(woodcut()[None])
    h = hatch(32).expand(16,1,32,32)
    for step in range(900):
        x = crops[t.randint(len(crops),(16,))]
        z = (x-x.mean((2,3),True))/(x.std((2,3),correction=0,keepdim=True)+.03)
        rgb = net(t.cat((z,h),1))
        content = F.avg_pool2d(rgb.mean(1,True)-(.48+.22*z),4).square().mean()
        style = (grams(rgb)-target).square().mean()
        opt.zero_grad()
        (content+28*style).backward()
        opt.step()
        with t.no_grad():
            for p in net.parameters():
                p.clamp_(-2,1.98)
    weights = t.cat([p.detach().flatten() for p in net.parameters()])
    packed = (weights*64).round().char().numpy()
    (HERE/'style_transfer_tiny.py').write_text(SOURCE % base64.b85encode(packed).decode())
    Image.fromarray(np.uint8(woodcut().permute(1,2,0).numpy()*255)).save(HERE/'woodcut.png')


if __name__ == '__main__':
    train()
