import torch as T
import torch.nn.functional as F
from data import documents, ROOT


class Segment(T.nn.Module):
    def __init__(self, skip):
        super().__init__()
        self.skip = skip
        a, b, c, d, e = (4, 4, 4, 4, 4) if skip else (5, 5, 6, 3, 7)
        self.layers = T.nn.ModuleList(
            T.nn.Conv2d(i, j, k, padding=k // 2)
            for i, j, k in [
                (1, a, 3),
                (a, b, 3),
                (b, c, 3),
                (c + b * skip, d, 3),
                (d + a * skip, e, 3),
                (e, 1, 1),
            ]
        )
        assert sum(p.numel() for p in self.parameters()) == 925

    def forward(self, x, qat=True):
        def conv(i, x):
            m = self.layers[i]

            def q(v):
                return (
                    v + ((v * 16).round().clamp(-16, 15) / 16 - v).detach()
                    if qat
                    else v
                )

            z = F.conv2d(x, q(m.weight), q(m.bias), padding=m.padding)
            return z.relu() if i < 5 else z[:, 0]

        def up(x, y):
            x = F.interpolate(x, scale_factor=2)
            return T.cat([x, y], 1) if self.skip else x

        a = conv(0, x[:, None])
        b = conv(1, F.avg_pool2d(a, 2))
        c = conv(2, F.avg_pool2d(b, 2))
        return conv(5, conv(4, up(conv(3, up(c, b)), a)))


def train(skip):
    T.manual_seed(17)
    T.set_num_threads(2)
    model = Segment(skip).to(memory_format=T.channels_last)
    opt = T.optim.AdamW(model.parameters(), lr=0.007)
    x, y = map(T.from_numpy, documents(8000))
    for epoch in range(16):
        if epoch == 10:
            opt.param_groups[0]["lr"] = 0.002
        for ids in T.randperm(len(x)).split(64):
            z = model(x[ids], epoch >= 7)
            t = y[ids].float()
            p = z.sigmoid()
            dice = 2 * (p * t).sum() / (p.sum() + t.sum())
            loss = F.binary_cross_entropy_with_logits(z, t) + 0.3 * (1 - dice)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(skip, epoch, dice.item(), flush=True)
    T.save(model.state_dict(), ROOT / ("document.pt" if skip else "ablation.pt"))


if __name__ == "__main__":
    train(True)
    train(False)
