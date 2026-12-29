"""Run train.py for the selected CNN, or train.py --fft for the baseline.

Uses the four NPZ files from https://codh.rois.ac.jp/kmnist/dataset/kmnist/.
Only verify.py opens the test split. GPU training can vary between runs.
"""
import argparse
import base64
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data/kmnist'
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'


def data():
    order = np.random.default_rng(17).permutation(60000)
    x, y = [np.load(DATA / f'kmnist-train-{s}.npz')['arr_0'][order]
            for s in ('imgs', 'labels')]
    assert x.shape == (60000, 28, 28) and y.shape == (60000,)
    return torch.tensor(x[:, None], device=DEVICE).float()/255, torch.tensor(y, device=DEVICE).long()


class Net(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.weights = nn.ParameterList(nn.Parameter(torch.randn(b, a, 3, 3))
                                        for a, b in zip([1]+widths, widths+[10]))

    def quant(self, w):
        return (w+1.5).round().clamp(0, 3)-1.5

    def forward(self, x, blend=1.):
        for i, w in enumerate(self.weights):
            x = F.conv2d(x, w + blend*(self.quant(w)-w).detach())
            if i < 2:
                x = F.max_pool2d(x, 2)
            x = F.group_norm(x, 1)
            if i < 3:
                x = x.relu()
        return x.flatten(1)*3.5


def augment(x):
    theta = torch.eye(2, 3, device=DEVICE) + torch.randn(len(x), 2, 3, device=DEVICE)*.078
    return F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)


def export(weights):
    # Pack input channel, dy, dx in the same order as sliding_window_view.
    arrays = [w.flatten(1).T.numpy().ravel() for w in weights]
    digits = np.concatenate(arrays)+1.5
    assert set(digits) <= {0,1,2,3}
    payload = base64.b85encode(np.packbits(np.column_stack((digits//2,digits%2)).astype('B'))).decode()
    # Centering and ReLU are homogeneous. The positive divisor from group
    # normalization cancels for one view. Sum raw scores across views.
    code = (f"import numpy as n,base64;w=(n.frombuffer(base64.b85decode('{payload}'),'B')[:,None]//[64,16,4,1]%4-1.5).ravel();"
            "v=n.lib.stride_tricks.sliding_window_view;"
            "c=lambda x,a,b,k:v(x,(3,3),(1,2)).reshape(len(x),s:=len(x[0])-2,s,-1)@w[a:b].reshape(-1,k);"
            "r=lambda x:n.maximum(x-x.mean((1,2,3),keepdims=1),0);"
            "p=lambda k,x:r(x[:,:k*2,:k*2].reshape(len(x),k,2,k,2,-1).max((2,4)));")
    expr = "v(n.pad(X**.65,1,'wrap'),(28,28)).reshape(9,28,28,1)"
    a = 0
    for op, arr, w in zip(['p(13,','p(5,','r(','('], arrays, weights):
        b = a+arr.size
        expr = f'{op}c({expr},{a},{b},{len(w)}))'
        a = b
    code += f'predict=lambda X:{expr}.sum(0).argmax()'
    assert code.isascii() and code.isprintable()
    return code


SHIFTS = [(0,0),(0,1),(1,0),(-1,0),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]


@torch.no_grad()
def evaluate(weights, x, y):
    scores = []
    for shift in SHIFTS:
        predictions = []
        for b in x.split(500):
            h = (b**.65).roll(shift, (2,3))
            for i, w in enumerate(weights):
                h = F.conv2d(h, w.to(DEVICE))
                if i < 2:
                    h = F.max_pool2d(h, 2)
                if i < 3:
                    h = (h-h.mean((1,2,3), keepdim=True)).relu()
            predictions.append(h.flatten(1))
        scores.append(torch.cat(predictions))
    pred = sum(scores).argmax(1)
    source = export(weights)
    module = {}
    exec(source, module)
    inputs = (x[:,0]*255).round().byte().cpu().numpy()
    actual = [module['predict'](z) for z in inputs]
    assert np.array_equal(actual, pred.cpu().numpy())
    print('views, bytes, validation:', len(scores), len(source), pred.eq(y).float().mean().item())
    assert len(source) < 2000
    return source.encode('ascii')


def fft_trial():
    # Keep low spatial frequencies of the image-weighted gradient derivatives.
    torch.set_num_threads(4)
    torch.manual_seed(17)
    x, y = data()
    def features(b):
        z = b[:, 0].cpu().numpy()
        g = np.stack(np.gradient(z, axis=(1,2)), 1)
        h = np.stack(np.gradient(g, axis=(1,2,3)), 1)
        a = np.fft.irfftn(z[:,None,None]*h, axes=(1,2,3,4))
        return a[:,:,:,:5,:8].reshape(len(b), 240)
    f = torch.tensor(np.concatenate([features(b) for b in x.split(128)]), dtype=torch.float32)
    f = (f-f[:55000].mean(0))/f[:55000].std(0).clamp_min(1e-6)
    y = y.cpu()
    net = nn.Sequential(nn.Linear(240,16), nn.ReLU(), nn.Linear(16,10))
    opt = torch.optim.AdamW(net.parameters(), lr=.005)
    for epoch in range(25):
        for ix in torch.randperm(55000).split(512):
            loss = F.cross_entropy(net(f[ix]), y[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
    print('FFT float validation', net(f[55000:]).argmax(1).eq(y[55000:]).float().mean().item())


def train(args):
    torch.manual_seed(17)
    torch.set_num_threads(4)
    x, y = data()
    model = Net([10, 14, 14]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=.028)
    n = 55000
    steps = n//args.batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, .035, epochs=args.epochs,
                 steps_per_epoch=steps, pct_start=.13, cycle_momentum=False)
    start = time.monotonic()
    best = -1
    for epoch in range(args.epochs):
        for j, ix in enumerate(torch.randperm(n, device=DEVICE)[:steps*args.batch].split(args.batch)):
            p = (epoch+j/steps)/args.epochs
            blend = min(1., max(0., (p-.22)*2))
            logits = model(augment(x[ix]), blend)
            loss = F.cross_entropy(logits, y[ix])
            if p > .25:
                # Pull the latent parameters away from rounding boundaries.
                penalty = sum((w-model.quant(w).detach()).square().mean() for w in model.weights)
                loss = loss + (p-.25)**3 * 16 * penalty
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
        with torch.no_grad():
            score = torch.cat([model(b) for b in x[n:].split(500)]).argmax(1).eq(y[n:]).float().mean().item()
            print(epoch+1, round(time.monotonic()-start, 1), round(loss.item(), 4), round(blend, 3), round(score, 5), flush=True)
            if score > best:
                best = score
                weights = [model.quant(w).cpu() for w in model.weights]
    source = evaluate(weights, x[n:], y[n:])
    (HERE / args.out).write_bytes(source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=65)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--out', default='retrained.py', help='Preserve the verified file by default')
    parser.add_argument('--fft', action='store_true')
    args = parser.parse_args()
    if args.fft:
        fft_trial()
    else:
        train(args)
