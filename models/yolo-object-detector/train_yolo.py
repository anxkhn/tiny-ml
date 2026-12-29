import torch as T
from torch.nn import functional as F
from data import scenes, ROOT

T.manual_seed(12)
T.set_num_threads(3)
layers = T.nn.ModuleList(
    T.nn.Conv2d(a, b, k)
    for a, b, k in [(1, 8, 3), (8, 12, 3), (12, 16, 3), (16, 15, 2)]
)
scales = [8, 10, 12, 10]


def forward(x, qat, features=False):
    x = x[:, None].contiguous(memory_format=T.channels_last)
    for i, (m, s) in enumerate(zip(layers, scales)):
        if features and i == 3:
            return x.flatten(1)

        def q(v):
            return v + ((v * s).round().clamp(-8, 7) / s - v).detach() if qat else v

        x = F.conv2d(x, q(m.weight), q(m.bias))
        if i < 3:
            x = x.relu()
        if i < 2:
            x = F.max_pool2d(x, 2)
    return x.flatten(1)


@T.no_grad()
def calibrate(x, y):
    # Optimize the four coordinate channels on the frozen quantized backbone.
    # A smaller step than the classification head reduces localization error.
    f = T.cat([forward(a, True, True) for a in x.split(256)])
    f = T.cat([f, T.ones(len(f), 1)], 1).double()
    gram = f.T @ f
    rhs = f.T @ y[:, 1:5].double() * 32
    q = T.linalg.solve(gram + T.eye(65) * 0.1, rhs).round().clamp(-8, 7)
    for _ in range(30):
        for j in range(65):
            q[j] = (
                (q[j] + (rhs[j] - gram[j] @ q) / gram[j, j].clamp(min=0.001))
                .round()
                .clamp(-8, 7)
            )
    head = layers[-1]
    head.weight[1:5].copy_(q[:-1].T.reshape(4, 16, 2, 2) / 10)
    head.bias[1:5].copy_(q[-1] / 10)
    T.save(layers.state_dict(), ROOT / "calibrated.pt")


def samples():
    x, y = map(T.from_numpy, scenes(24000))
    y[..., 1:5] = (y[..., 1:5] - T.tensor([16, 16, 12, 16])) / 4
    y[..., 1] -= T.arange(3) * 4
    y[..., 2] -= T.arange(3)[:, None] * 4
    x = x[:, 4:60, 4:60].unfold(1, 24, 16).unfold(2, 24, 16).reshape(-1, 24, 24)
    y = y.reshape(-1, 6)
    obj, empty = [T.where(y[:, 0] == v)[0] for v in (1, 0)]
    return x, y, obj, empty


def train():
    x, y, obj, empty = samples()
    opt = T.optim.AdamW(layers.parameters(), lr=0.003)
    for epoch in range(24):
        qat = epoch >= 10
        opt.param_groups[0]["lr"] = (
            0.004 if epoch < 10 else 0.0015 if epoch < 19 else 0.0004
        )
        correct = total = 0
        sample = T.cat((obj, empty[T.randperm(len(empty))[: len(obj) // 2]]))
        for ids in sample[T.randperm(len(sample))].split(256):
            z = forward(x[ids], qat)
            t = y[ids]
            pos = t[..., 0] > 0
            p, g = z[pos], t[pos]
            loss = (
                F.binary_cross_entropy_with_logits(z[..., 0], t[..., 0]) * 3
                + F.cross_entropy(p[:, 5:], g[:, 5].long())
                + F.mse_loss(p[:, 1:5], g[:, 1:5]) * 2
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            correct += (p[:, 5:].argmax(1) == g[:, 5]).sum().item()
            total += len(g)
        print(epoch, correct / total, loss.item(), flush=True)
        T.save(layers.state_dict(), ROOT / "patch.pt")
    calibrate(x[obj], y[obj])


if __name__ == "__main__":
    train()
