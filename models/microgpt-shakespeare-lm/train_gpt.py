"""Train one pre-norm decoder block. Export straight-through INT3 weights."""

import math
import runpy
from base64 import b85encode

import numpy as np
import torch
import torch.nn.functional as F

from data import HERE, corpus

torch.set_num_threads(3)
torch.manual_seed(35)
text = corpus()[0]
chars = "".join(sorted(set(text)))
assert len(chars) == 65
ids = torch.tensor(list(map(chars.index, text)))
T, D, H = 12, 16, 4
# Token, absolute position, QKV, relative position, attention output, MLP, head.
shapes = [(65, D), (T, D), (D, 3 * D), (H, T), (D, D), (D, 48), (48, D), (D, 65)]
scales = [0.12, 0.03, 0.14, 1.0, 0.06, 0.14, 0.08, 0.28]
params = [torch.nn.Parameter(torch.randn(s) * v) for s, v in zip(shapes, scales)]
pos = torch.arange(T)
dist = pos[:, None] - pos
opt = torch.optim.AdamW(params, lr=0.005)


def forward(i, mix):
    weights = []
    for p, s in zip(params, scales):
        q = (p / s).clamp(-4, 3).round() * s
        weights.append(p + mix * (q - p).detach())
    e, p, w, r, o, a, b, u = weights
    x = e[i] + p
    q, k, v = (
        (F.layer_norm(x, (D,)) @ w).view(-1, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
    )
    bias = r[:, dist].masked_fill(dist < 0, -torch.inf)
    z = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    x = x + z.transpose(1, 2).reshape_as(x) @ o
    x = x + F.relu(F.layer_norm(x, (D,)) @ a) @ b
    return F.layer_norm(x, (D,)) @ u


steps = 14500
for step in range(steps):
    batch = ids[torch.randint(len(ids) - T, (96, 1)) + torch.arange(T + 1)]
    mix = min(1.0, max(0.0, (step - 5000) / 5000))
    logits = forward(batch[:, :-1], mix)
    loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
    opt.zero_grad()
    loss.backward()
    opt.param_groups[0]["lr"] = (
        0.00008 + 0.005 * (1 + math.cos(math.pi * step / steps)) / 2
    )
    opt.step()
    with torch.no_grad():
        for p, s in zip(params, scales):
            p.clamp_(-4 * s, 3 * s)
    if step % 1000 == 0:
        print(step, loss.item() / math.log(2), flush=True)

q = np.concatenate(
    [(p.detach().numpy() / s).round().ravel() + 4 for p, s in zip(params, scales)]
).astype("u1")
blob = b85encode(np.packbits(q[:, None] >> [2, 1, 0] & 1).tobytes()).decode()
src = (
    (HERE / "gpt.template")
    .read_text()
    .replace("CHARS", repr(chars))
    .replace("BLOB", blob)
)
assert len(src.encode("ascii")) < 4500, len(src)
artifact = HERE / "microgpt_tiny.py"
artifact.write_text(src)
model = runpy.run_path(str(artifact))["model"]
np.testing.assert_allclose(
    model(batch[:4, :-1].numpy()),
    forward(batch[:4, :-1], 1).detach().numpy(),
    atol=0.0001,
)
