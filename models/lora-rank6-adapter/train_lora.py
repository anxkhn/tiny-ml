"""Shared spatial projection on both axes, followed by a small MLP."""

import numpy as np
import torch
import torch.nn.functional as F

from data import HERE, mnist

torch.set_num_threads(2)
torch.manual_seed(35)
images, labels = mnist("train")
x = (
    torch.tensor(images[:, 2:26, 2:26], dtype=torch.float32)
    .reshape(-1, 12, 2, 12, 2)
    .mean((2, 4))
    / 255
)
y = torch.tensor(labels)
w = torch.nn.Parameter(torch.eye(12))
net = torch.nn.Sequential(
    torch.nn.Flatten(),
    torch.nn.Linear(144, 80),
    torch.nn.ReLU(),
    torch.nn.Linear(80, 10),
)
opt = torch.optim.Adam(
    [{"params": [w], "lr": 0.0002}, {"params": net.parameters(), "lr": 0.004}]
)
for epoch in range(12):
    for i in torch.randperm(len(x)).split(256):
        loss = F.cross_entropy(net(w @ x[i] @ w.T), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()

net.requires_grad_(False)
w.requires_grad_(False)
base = [w, *net.parameters()]
saved = [p.numpy().astype("float16") for p in base]
np.savez(HERE / "base_model.npz", *saved)
for p, v in zip(base, saved):
    p.copy_(torch.tensor(v))

# A half-turn and cyclic shift reflect each axis about a new center.
# Fit the first projection on paired training views, then tune on shifted labels.
rank = alpha = 6
a = torch.nn.Parameter(torch.randn(rank, 12) * 0.2)
b = torch.nn.Parameter(torch.zeros(12, rank))
opt = torch.optim.Adam([a, b], lr=0.025)
for epoch in range(6):
    if epoch == 4:
        opt = torch.optim.Adam([a, b], lr=0.001)
    for i in torch.randperm(len(x)).split(256):
        u = w + (alpha / rank) * b @ a
        z = x[i].flip((1, 2)).roll((2, 2), (1, 2))
        if epoch < 4:
            loss = F.mse_loss(u @ z, w @ x[i].flip(2).roll(2, 2))
        else:
            loss = F.cross_entropy(net(u @ z @ u.T), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
assert all(np.array_equal(p.numpy(), v) for p, v in zip(base, saved))
q = torch.cat([b.T, a]).detach().numpy()
scale = abs(q).max() / 40
blob = bytes((np.rint(q / scale) + 82).astype("u1").ravel())
src = f"""import numpy as n
def apply_lora(base,x):
 b,a=(n.frombuffer({blob!r},'B').reshape(2,6,12)*1.-82)*{scale:.7f}
 w=base+b.T@a
 return w@x@w.T
"""
assert len(src) < 350
(HERE / "lora_tiny.py").write_text(src)
