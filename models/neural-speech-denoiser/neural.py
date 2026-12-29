"""Quantize hidden weights, biases and readout together for the two audio MLPs."""
from base64 import b85encode
import numpy as np
import torch
from torch import nn


def fit(inputs, targets, loss, steps, batch):
    torch.set_num_threads(1)
    torch.manual_seed(731)
    x, y = map(torch.as_tensor, (inputs, targets))
    model = nn.Sequential(nn.Linear(x.shape[-1], 8), nn.Tanh(), nn.Linear(8, 1))
    opt = torch.optim.Adam(model.parameters(), lr=.016)
    for _ in range(steps):
        idx = torch.randint(len(x), (batch,))
        error = loss(model(x[idx]).squeeze(-1), y[idx])
        opt.zero_grad()
        error.backward()
        opt.step()
    a, b, c, d = [p.detach().numpy() for p in model.parameters()]
    weights = np.r_[np.c_[a, b, c.T].ravel(), d]
    scale = int(127/abs(weights).max())
    return b85encode(np.rint(weights*scale).astype('b')).decode(), scale
