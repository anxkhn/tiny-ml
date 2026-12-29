"""EuroSAT refinement. Keep the initial checkpoint for comparison."""

import torch
from torch.nn import functional as F

from train import DEVICE, HERE, Layer, data, model


def refine():
    torch.manual_seed(43)
    path = HERE.parents[1] / "data/eurosat"
    net = model("eurosat")
    net.load_state_dict(
        torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    )
    net.to(DEVICE)
    Layer.mix = 1
    x, y = data("eurosat", "train")
    v, t = data("eurosat", "val")
    # Start on the deployed grid so small optimizer updates do not flip many bins.
    with torch.no_grad():
        for layer in net[::2]:
            q, step = layer.grid()
            layer.weight.copy_(q * step)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    best = 0
    for e in range(32):
        net.train()
        opt.param_groups[0]["lr"] = 0.00005 + 0.0015 * (1 - e / 32) ** 1.5
        for ids in torch.randperm(len(x), device=DEVICE).split(256):
            z = x[ids].rot90(torch.randint(4, ()).item(), (2, 3))
            if torch.rand(()) < 0.5:
                z = z.flip(2)
            z = z + torch.randn(len(z), 3, 1, 1, device=DEVICE) * 0.025
            loss = F.cross_entropy(net(z).mean((2, 3)) * 3, y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            for layer in net[::2]:
                layer.bn.reset_running_stats()
                layer.bn.momentum = None
            for batch in x.split(256):
                net(batch)
            for layer in net[::2]:
                layer.bn.momentum = 0.1
            net.eval()
            logits = sum(
                torch.cat([net(batch).mean((2, 3)) for batch in view.split(256)])
                for view in (v, v.flip(2), v.transpose(2, 3), v.flip(3).transpose(2, 3))
            )
            score = (logits.argmax(1) == t).float().mean().item()
            if score > best:
                best = score
                torch.save(net.state_dict(), path / "refined.pt")
            print(e, score, best, flush=True)


if __name__ == "__main__":
    refine()
