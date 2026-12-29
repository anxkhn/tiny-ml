"""Train one model with: python train.py sign_lang."""

import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

from datasets_cv import HERE, load

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
# Each tuple specifies output channels, kernel width and max-pool width.
CONFIG = {
    "sign_lang": [
        (8, 3, 2),
        (10, 3, 2),
        (14, 2, 1),
        (16, 2, 1),
        (14, 2, 1),
        (24, 1, 1),
    ],
}


class Layer(nn.Conv2d):
    mix = 0

    def __init__(self, inputs, outputs, kernel, pool):
        super().__init__(inputs, outputs, kernel, bias=False)
        self.bn = nn.BatchNorm2d(outputs)
        self.pool = pool

    def grid(self):
        w = self.weight.detach()
        step = w.square().mean((1, 2, 3), keepdim=True).sqrt() * 0.62
        return (w / step).round().clamp(-4, 3), step

    def forward(self, x):
        w = self.weight
        if self.mix:
            q, step = self.grid()
            w = w + self.mix * (q * step - w.detach())
        x = self.bn(F.conv2d(x, w))
        return F.max_pool2d(x, 2) if self.pool == 2 else x


def data(name, part):
    x, y = load(name, part)
    x = torch.tensor(x, device=DEVICE).float()
    y = torch.tensor(y, device=DEVICE).long()
    if name == "sign_lang":
        y -= (y > 9).long()
    if name == "eurosat":
        return (x.permute(0, 3, 1, 2) - 100) / 40, y
    return (x[:, None] - 128) / 64, y


def model(name):
    layers = CONFIG[name]
    net = nn.Sequential()
    inputs = 3 if name == "eurosat" else 1
    for c, k, p in layers:
        net.append(Layer(inputs, c, k, p))
        net.append(nn.ReLU())
        inputs = c
    return net[:-1]


def train(name, epochs=60):
    torch.manual_seed(42)
    torch.set_num_threads(3)
    x, y = data(name, "train")
    v, t = data(name, "val")
    net = model(name).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    best = 0
    start = time.time()
    for e in range(epochs):
        net.train()
        Layer.mix = max(0, min(1, (e - 12) / 19))
        opt.param_groups[0]["lr"] = 0.0002 + 0.009 * min(1, (epochs - e) / 32) ** 1.6
        for ids in torch.randperm(len(x), device=DEVICE).split(256):
            z = x[ids]
            shape = (len(z), 1, 1, 1)
            if name == "eurosat":
                for d in (2, 3):
                    z = torch.where(
                        torch.rand(shape, device=DEVICE) < 0.5, z.flip(d), z
                    )
                if torch.rand(()) < 0.5:
                    z = z.transpose(2, 3)
                z = z + torch.randn(len(z), 3, 1, 1, device=DEVICE) * 0.045
            else:
                if name == "sign_lang":
                    theta = (
                        torch.eye(2, 3, device=DEVICE)
                        + torch.randn(len(z), 2, 3, device=DEVICE) * 0.055
                    )
                    grid = F.affine_grid(theta, z.shape, align_corners=False)
                    z = F.grid_sample(
                        z, grid, padding_mode="border", align_corners=False
                    )
                else:
                    a, b = torch.randint(-1, 2, (2,)).tolist()
                    z = z.roll((a, b), (2, 3))
                z = z * (
                    1 + 0.12 * torch.randn(shape, device=DEVICE)
                ) + 0.1 * torch.randn(shape, device=DEVICE)
            loss = F.cross_entropy(net(z).mean((2, 3)) * 3, y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(z).mean((2, 3)) for z in v.split(256)])
            score = (pred.argmax(1) == t).float().mean().item()
            if Layer.mix == 1 and score > best:
                best = score
                torch.save(
                    net.state_dict(), HERE.parents[1] / "data" / name / "best.pt"
                )
            if e % 5 == 0 or e == epochs - 1:
                print(name, e, round(time.time() - start, 1), score, best, flush=True)


if __name__ == "__main__":
    train(sys.argv[1])
